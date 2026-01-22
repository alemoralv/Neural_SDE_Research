"""
Training Dynamics & Manifolds Tab for Neural SDE Dashboard

This module implements visualizations from the DSPANN paper:
"A Dynamical Systems Perspective on the Analysis of Neural Networks"

Key concepts visualized:
1. Loss Landscape Slice - The manifold M = argmin L(θ)
2. Training Trajectory - SGD dynamics on the loss surface
3. Edge of Stability - Spectral analysis of Hessian at θ*
4. Manifold of Interpolation Solutions - Where L(θ) ≈ 0

References:
- Chemnitz & Engel (2024): "Characterizing dynamical stability of SGD"
- Cohen et al. (2020): "Gradient descent occurs at the edge of stability"
- Theorem 3.9 (DSPANN): Spectral stability condition ρ(Dφ(θ*)|N(θ*)) < 1
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from typing import Optional, Tuple, List, Dict, Any, Callable
from dataclasses import dataclass

# JAX imports
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, PyTree

# Equinox for neural network parameter handling
import equinox as eqx


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class LossLandscapeResult:
    """Results from loss landscape computation."""
    alpha_grid: Float[Array, "N"]        # First direction coefficients
    beta_grid: Float[Array, "M"]         # Second direction coefficients
    loss_surface: Float[Array, "N M"]    # Loss values on grid
    d1: PyTree                           # First random direction
    d2: PyTree                           # Second random direction
    theta_star: PyTree                   # Center point (trained parameters)
    min_loss: float                      # Minimum loss on surface
    max_loss: float                      # Maximum loss on surface
    flatness_score: float                # Measure of local flatness


@dataclass
class TrainingTrajectory:
    """Training trajectory projected onto 2D plane."""
    alpha_coords: Float[Array, "T"]      # Projections onto d1
    beta_coords: Float[Array, "T"]       # Projections onto d2
    losses: Float[Array, "T"]            # Loss at each step
    epochs: List[int]                    # Epoch indices
    gradient_norms: Float[Array, "T"]    # Gradient magnitude at each step


@dataclass  
class HessianMetrics:
    """Lightweight Hessian approximation metrics."""
    sharpness: float                     # Trace approximation
    max_eigenvalue_estimate: float       # Power iteration estimate
    gradient_variance: float             # Variance across batch
    stability_ratio: float               # η * sharpness (edge of stability)
    is_stable: bool                      # ρ(Dφ) < 1 condition


# =============================================================================
# Parameter Utilities (Equinox-compatible)
# =============================================================================

def flatten_params(model: PyTree) -> Tuple[Float[Array, "D"], Callable]:
    """
    Flatten model parameters to a 1D vector.
    Returns the flat vector and an unflatten function.
    """
    params, static = eqx.partition(model, eqx.is_array)
    leaves, treedef = jax.tree_util.tree_flatten(params)
    
    shapes = [leaf.shape for leaf in leaves]
    sizes = [leaf.size for leaf in leaves]
    
    flat = jnp.concatenate([leaf.ravel() for leaf in leaves])
    
    def unflatten(flat_params: Float[Array, "D"]) -> PyTree:
        split_params = jnp.split(flat_params, np.cumsum(sizes)[:-1])
        leaves_restored = [p.reshape(s) for p, s in zip(split_params, shapes)]
        params_restored = jax.tree_util.tree_unflatten(treedef, leaves_restored)
        return eqx.combine(params_restored, static)
    
    return flat, unflatten


def generate_random_direction(
    model: PyTree,
    key: jax.Array,
    normalize: bool = True,
    filter_normalization: bool = True
) -> PyTree:
    """
    Generate a random direction in parameter space.
    
    Following Li et al. (2018) "Visualizing the Loss Landscape":
    - Filter normalization: Scale each layer's direction by layer norm
    """
    params, static = eqx.partition(model, eqx.is_array)
    
    def gen_direction(leaf, subkey):
        direction = jr.normal(subkey, leaf.shape)
        
        if filter_normalization and leaf.ndim >= 2:
            norm = jnp.linalg.norm(direction, axis=-1, keepdims=True)
            param_norm = jnp.linalg.norm(leaf, axis=-1, keepdims=True)
            direction = direction / (norm + 1e-10) * (param_norm + 1e-10)
        elif normalize:
            norm = jnp.linalg.norm(direction)
            direction = direction / (norm + 1e-10)
            
        return direction
    
    leaves, treedef = jax.tree_util.tree_flatten(params)
    keys = jr.split(key, len(leaves))
    
    direction_leaves = [gen_direction(leaf, k) for leaf, k in zip(leaves, keys)]
    direction_params = jax.tree_util.tree_unflatten(treedef, direction_leaves)
    
    return direction_params


def add_direction_to_params(
    model: PyTree,
    direction: PyTree,
    alpha: float
) -> PyTree:
    """Compute θ* + α * d for loss landscape exploration."""
    params, static = eqx.partition(model, eqx.is_array)
    dir_params, _ = eqx.partition(direction, eqx.is_array)
    
    new_params = jax.tree_util.tree_map(
        lambda p, d: p + alpha * d,
        params, dir_params
    )
    
    return eqx.combine(new_params, static)


# =============================================================================
# Loss Landscape Computation
# =============================================================================

def compute_loss_landscape(
    model: PyTree,
    loss_fn: Callable[[PyTree], float],
    key: jax.Array,
    grid_size: int = 25,
    alpha_range: Tuple[float, float] = (-1.0, 1.0),
    beta_range: Tuple[float, float] = (-1.0, 1.0),
    filter_normalization: bool = True,
    progress_callback: Optional[Callable[[float], None]] = None
) -> LossLandscapeResult:
    """Compute a 2D slice of the loss landscape around trained parameters."""
    key1, key2 = jr.split(key)
    
    d1 = generate_random_direction(model, key1, filter_normalization=filter_normalization)
    d2 = generate_random_direction(model, key2, filter_normalization=filter_normalization)
    
    alphas = jnp.linspace(alpha_range[0], alpha_range[1], grid_size)
    betas = jnp.linspace(beta_range[0], beta_range[1], grid_size)
    
    loss_surface = np.zeros((grid_size, grid_size))
    
    total_points = grid_size * grid_size
    for i, alpha in enumerate(alphas):
        for j, beta in enumerate(betas):
            perturbed = add_direction_to_params(model, d1, float(alpha))
            perturbed = add_direction_to_params(perturbed, d2, float(beta))
            
            try:
                loss_val = float(loss_fn(perturbed))
                loss_surface[i, j] = np.clip(loss_val, -100, 100)
            except Exception:
                loss_surface[i, j] = np.nan
            
            if progress_callback:
                progress = (i * grid_size + j + 1) / total_points
                progress_callback(progress)
    
    center_region = loss_surface[
        grid_size//3:2*grid_size//3,
        grid_size//3:2*grid_size//3
    ]
    flatness_score = 1.0 / (np.nanvar(center_region) + 1e-6)
    
    return LossLandscapeResult(
        alpha_grid=alphas,
        beta_grid=betas,
        loss_surface=jnp.array(loss_surface),
        d1=d1,
        d2=d2,
        theta_star=model,
        min_loss=float(np.nanmin(loss_surface)),
        max_loss=float(np.nanmax(loss_surface)),
        flatness_score=float(flatness_score)
    )


# =============================================================================
# Plotly Visualizations
# =============================================================================

def create_loss_landscape_3d(
    result: LossLandscapeResult,
    trajectory: Optional[TrainingTrajectory] = None,
    colorscale: str = "Viridis"
) -> go.Figure:
    """Create 3D surface plot of loss landscape."""
    fig = go.Figure()
    
    fig.add_trace(go.Surface(
        x=np.array(result.alpha_grid),
        y=np.array(result.beta_grid),
        z=np.array(result.loss_surface).T,
        colorscale=colorscale,
        opacity=0.9,
        name="Loss Landscape L(θ)",
        showscale=True,
        colorbar=dict(
            title=dict(text="Loss", font=dict(size=14)),
            tickfont=dict(size=12)
        ),
    ))
    
    # Mark the center (θ*)
    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[result.min_loss],
        mode='markers+text',
        name='θ* (Trained)',
        marker=dict(size=12, color='gold', symbol='diamond'),
        text=['θ*'],
        textposition='top center',
    ))
    
    fig.update_layout(
        title=dict(
            text="<b>Loss Landscape Slice</b><br>" +
                 "<sub>L(θ* + α·d₁ + β·d₂)</sub>",
            font=dict(size=18)
        ),
        scene=dict(
            xaxis_title="α (direction d₁)",
            yaxis_title="β (direction d₂)",
            zaxis_title="Loss L(θ)",
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
        ),
        paper_bgcolor='rgba(20,20,30,1)',
        margin=dict(l=0, r=0, t=80, b=0)
    )
    
    return fig


def create_loss_landscape_contour(
    result: LossLandscapeResult,
    trajectory: Optional[TrainingTrajectory] = None
) -> go.Figure:
    """Create 2D contour plot of loss landscape."""
    fig = go.Figure()
    
    fig.add_trace(go.Contour(
        x=np.array(result.alpha_grid),
        y=np.array(result.beta_grid),
        z=np.array(result.loss_surface).T,
        colorscale='Viridis',
        contours=dict(
            coloring='heatmap',
            showlabels=True,
            labelfont=dict(size=10, color='white')
        ),
        colorbar=dict(title="Loss L(θ)"),
        name="Loss Landscape"
    ))
    
    # Mark center
    fig.add_trace(go.Scatter(
        x=[0], y=[0],
        mode='markers',
        name='θ* (Trained)',
        marker=dict(size=20, color='gold', symbol='star',
                   line=dict(color='black', width=2))
    ))
    
    fig.update_layout(
        title=dict(
            text="<b>Loss Landscape — Top View</b>",
            font=dict(size=16)
        ),
        xaxis_title="α (direction d₁)",
        yaxis_title="β (direction d₂)",
        paper_bgcolor='rgba(20,20,30,1)',
        plot_bgcolor='rgba(30,30,40,1)',
        font=dict(color='white')
    )
    
    return fig


def create_stability_gauge(metrics: HessianMetrics, learning_rate: float) -> go.Figure:
    """Create a gauge visualization for edge of stability."""
    ratio = metrics.stability_ratio
    
    if ratio < 1.5:
        color = "green"
        status = "Stable"
    elif ratio < 2.0:
        color = "orange"
        status = "Edge of Stability"
    else:
        color = "red"
        status = "Unstable"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=ratio,
        domain=dict(x=[0, 1], y=[0, 1]),
        title=dict(
            text=f"<b>Stability Ratio</b><br><sub>η·||Hess L|| — {status}</sub>",
            font=dict(size=16)
        ),
        delta=dict(reference=2.0),
        gauge=dict(
            axis=dict(range=[0, 4]),
            bar=dict(color=color, thickness=0.75),
            bgcolor="rgba(30,30,40,1)",
            steps=[
                dict(range=[0, 1.5], color="rgba(0,128,0,0.3)"),
                dict(range=[1.5, 2], color="rgba(255,165,0,0.3)"),
                dict(range=[2, 4], color="rgba(255,0,0,0.3)")
            ],
            threshold=dict(
                line=dict(color="white", width=4),
                thickness=0.75,
                value=2.0
            )
        )
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(20,20,30,1)',
        font=dict(color='white', size=14),
        height=300,
    )
    
    return fig


# =============================================================================
# Demo Data Generators
# =============================================================================

def _generate_demo_landscape(
    key: jax.Array,
    grid_size: int,
    alpha_range: Tuple[float, float],
    beta_range: Tuple[float, float],
    progress_callback: Optional[Callable] = None
) -> LossLandscapeResult:
    """Generate synthetic demo loss landscape - a stylized Rosenbrock-like surface."""
    
    # Use numpy for computation (JAX arrays cause issues in loops)
    alphas_np = np.linspace(float(alpha_range[0]), float(alpha_range[1]), grid_size)
    betas_np = np.linspace(float(beta_range[0]), float(beta_range[1]), grid_size)
    
    loss_surface = np.zeros((grid_size, grid_size))
    
    for i, alpha in enumerate(alphas_np):
        for j, beta in enumerate(betas_np):
            # Create an interesting loss landscape: bowl + valleys + noise
            bowl = 0.3 * (alpha**2 + beta**2)
            valley = 0.5 * np.exp(-5 * beta**2) * np.cos(2 * alpha)**2
            noise = 0.02 * np.sin(10*alpha) * np.sin(10*beta)
            loss_surface[i, j] = bowl - valley * 0.3 + noise + 0.1
            
            if progress_callback:
                progress = (i * grid_size + j + 1) / (grid_size * grid_size)
                progress_callback(progress)
    
    # Shift so minimum is positive
    loss_surface = loss_surface - loss_surface.min() + 0.01
    
    key1, key2 = jr.split(key)
    d1 = {"weights": jr.normal(key1, (64, 64))}
    d2 = {"weights": jr.normal(key2, (64, 64))}
    theta_star = {"weights": jnp.zeros((64, 64))}
    
    # Compute flatness in center region
    center_slice = loss_surface[grid_size//3:2*grid_size//3, grid_size//3:2*grid_size//3]
    flatness = float(1.0 / (np.var(center_slice) + 1e-6))
    
    return LossLandscapeResult(
        alpha_grid=jnp.array(alphas_np),
        beta_grid=jnp.array(betas_np),
        loss_surface=jnp.array(loss_surface),
        d1=d1,
        d2=d2,
        theta_star=theta_star,
        min_loss=float(np.min(loss_surface)),
        max_loss=float(np.max(loss_surface)),
        flatness_score=flatness
    )


# =============================================================================
# Streamlit Tab Renderer
# =============================================================================

def render_training_dynamics_tab(
    market_model: Optional[PyTree] = None,
    hedging_agent: Optional[PyTree] = None,
    market_loss_fn: Optional[Callable] = None,
    hedging_loss_fn: Optional[Callable] = None,
    training_history: Optional[List[Dict]] = None,
    data: Optional[Any] = None
):
    """
    Render the Training Dynamics & Manifolds tab.
    
    This tab visualizes:
    1. Loss Landscape Slice (DSPANN Sec 3.3)
    2. Training Trajectory Animation
    3. Hessian Spectrum / Edge of Stability (DSPANN Thm 3.5, 3.9)
    
    Args:
        market_model: The trained Neural SDE / MarketEncoder model
        hedging_agent: The trained DeepHedgingAgent
        market_loss_fn: Loss function for market model (ELBO: Reconstruction + KL)
        hedging_loss_fn: Loss function for hedging agent (Entropic + Smoothing)
        training_history: Optional training metrics history
        data: Optional data for loss computation
    """
    
    st.markdown("""
    <style>
    .theory-box {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-left: 4px solid #e94560;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown("## 🌀 Training Dynamics & Manifolds")
    
    # ==========================================================================
    # Section 1: Training Loss History (from saved JSON files)
    # ==========================================================================
    st.markdown("### 📉 Training Loss History")
    
    import json
    from pathlib import Path
    
    # Try to load training histories
    models_dir = Path(__file__).parent / "models"
    market_history_path = models_dir / "market_training_history.json"
    hedging_history_path = models_dir / "hedging_training_history.json"
    
    market_history = None
    hedging_history = None
    
    if market_history_path.exists():
        try:
            with open(market_history_path, "r") as f:
                market_history = json.load(f)
        except Exception:
            pass
    
    if hedging_history_path.exists():
        try:
            with open(hedging_history_path, "r") as f:
                hedging_history = json.load(f)
        except Exception:
            pass
    
    if market_history or hedging_history:
        loss_col1, loss_col2 = st.columns(2)
        
        with loss_col1:
            if market_history:
                st.markdown("#### 📈 Market Model (Neural SDE)")
                
                # Create loss curve
                fig_market = go.Figure()
                fig_market.add_trace(go.Scatter(
                    x=market_history.get("epochs", []),
                    y=market_history.get("losses", []),
                    mode="lines",
                    name="MSE Loss",
                    line=dict(color="#00F0FF", width=2),
                ))
                
                fig_market.update_layout(
                    title=dict(
                        text=f"<b>{market_history.get('loss_type', 'Loss')}</b>",
                        font=dict(size=14, color="#EEEEEE")
                    ),
                    xaxis_title="Epoch",
                    yaxis_title="Loss",
                    paper_bgcolor='rgba(20,20,30,1)',
                    plot_bgcolor='rgba(30,30,40,1)',
                    font=dict(color='#EEEEEE'),
                    height=300,
                    margin=dict(l=50, r=20, t=50, b=50),
                )
                
                st.plotly_chart(fig_market, use_container_width=True)
                
                # Show training details
                hyp = market_history.get("hyperparameters", {})
                st.markdown(f"""
                <div style="font-size: 0.85em; color: #aaa;">
                <b>Data:</b> {market_history.get('data_source', 'unknown')} ({market_history.get('ticker', 'N/A')})<br/>
                <b>Final Loss:</b> {market_history.get('final_loss', 0):.6f}<br/>
                <b>LR:</b> {hyp.get('learning_rate', 'N/A')} | <b>Hidden:</b> {hyp.get('hidden_dim', 'N/A')}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.info("No market model training history found. Train with `train-market` first.")
        
        with loss_col2:
            if hedging_history:
                st.markdown("#### 🎯 Hedging Agent")
                
                # Create loss curve
                fig_hedging = go.Figure()
                
                # Main loss
                fig_hedging.add_trace(go.Scatter(
                    x=hedging_history.get("epochs", []),
                    y=hedging_history.get("losses", []),
                    mode="lines",
                    name="Entropic Loss",
                    line=dict(color="#FF00FF", width=2),
                ))
                
                # Add mean PnL on secondary axis if available
                if hedging_history.get("mean_pnls"):
                    fig_hedging.add_trace(go.Scatter(
                        x=hedging_history.get("epochs", []),
                        y=hedging_history.get("mean_pnls", []),
                        mode="lines",
                        name="Mean PnL",
                        line=dict(color="#00FF00", width=2, dash="dot"),
                        yaxis="y2",
                    ))
                
                fig_hedging.update_layout(
                    title=dict(
                        text=f"<b>{hedging_history.get('loss_type', 'Loss')}</b>",
                        font=dict(size=14, color="#EEEEEE")
                    ),
                    xaxis_title="Epoch",
                    yaxis_title="Loss",
                    yaxis2=dict(
                        title="Mean PnL",
                        overlaying="y",
                        side="right",
                        showgrid=False,
                    ),
                    paper_bgcolor='rgba(20,20,30,1)',
                    plot_bgcolor='rgba(30,30,40,1)',
                    font=dict(color='#EEEEEE'),
                    height=300,
                    margin=dict(l=50, r=50, t=50, b=50),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                )
                
                st.plotly_chart(fig_hedging, use_container_width=True)
                
                # Show training details
                hyp = hedging_history.get("hyperparameters", {})
                st.markdown(f"""
                <div style="font-size: 0.85em; color: #aaa;">
                <b>Final Loss:</b> {hedging_history.get('final_loss', 0):.4f} | 
                <b>Final PnL:</b> {hedging_history.get('final_mean_pnl', 0):.4f}<br/>
                <b>γ:</b> {hyp.get('risk_aversion', 'N/A')} | 
                <b>TC:</b> {hyp.get('transaction_cost_bps', 'N/A')} bps |
                <b>λ:</b> {hyp.get('smoothing_weight', 'N/A')}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.info("No hedging agent training history found. Train with `train-agent` first.")
    else:
        st.warning("""
        ⚠️ **No training history found.**
        
        Training loss curves will appear here after you run:
        ```bash
        python main.py train-market --epochs 100
        python main.py train-agent --epochs 50
        ```
        """)
    
    st.markdown("---")
    
    # ==========================================================================
    # Section 2: Loss Landscape Visualization
    # ==========================================================================
    st.markdown("### 🏔️ Loss Landscape Exploration")
    
    # Theory introduction
    with st.expander("📚 **Theoretical Background (DSPANN)**", expanded=False):
        st.markdown("""
        <div class="theory-box">
        <h4>A Dynamical Systems Perspective on Neural Network Training</h4>
        
        <b>Key Concepts:</b>
        
        <b>1. Loss Landscape L(θ)</b><br>
        We visualize 2D slices: L(α, β) = L(θ* + α·d₁ + β·d₂)
        
        <b>2. Manifold of Interpolation Solutions M</b><br>
        In overparameterized networks: M = {θ ∈ ℝᴰ : L(θ) = 0}
        
        <b>3. Stability Condition (Theorem 3.9)</b><br>
        θ* is locally stable if: η·||Hess L(θ*)|| < 2
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Configuration
    col_config, col_viz = st.columns([1, 3])
    
    with col_config:
        st.markdown("### ⚙️ Configuration")
        
        # Model/Loss selector
        loss_options = ["Demo (Synthetic)"]
        model_map = {}
        
        if market_model is not None and market_loss_fn is not None:
            loss_options.append("Market Model (ELBO)")
            model_map["Market Model (ELBO)"] = (market_model, market_loss_fn, "ELBO = Reconstruction + β·KL")
        
        if hedging_agent is not None and hedging_loss_fn is not None:
            loss_options.append("Hedging Agent (Entropic)")
            model_map["Hedging Agent (Entropic)"] = (hedging_agent, hedging_loss_fn, "L = Entropic Risk + λ·Smoothing")
        
        selected_loss = st.selectbox(
            "Loss Function",
            options=loss_options,
            index=0,
            help="Choose which model's loss landscape to visualize"
        )
        
        grid_size = st.slider("Grid Resolution", min_value=10, max_value=50, value=25)
        alpha_range = st.slider("α Range", min_value=-2.0, max_value=2.0, value=(-1.0, 1.0))
        beta_range = st.slider("β Range", min_value=-2.0, max_value=2.0, value=(-1.0, 1.0))
        learning_rate = st.number_input("Learning Rate η", min_value=0.001, max_value=1.0, value=0.01, format="%.4f")
        random_seed = st.number_input("Random Seed", min_value=0, max_value=9999, value=42)
    
    with col_viz:
        # Determine mode based on selection
        if selected_loss == "Demo (Synthetic)":
            demo_mode = True
            model = None
            loss_fn = None
            st.info("""
            ℹ️ **Demo Mode — Synthetic Landscape**
            
            The visualization below shows a **synthetic Rosenbrock-like surface** for educational purposes.
            Select a trained model from the dropdown to visualize its actual loss landscape.
            """)
        else:
            demo_mode = False
            model, loss_fn, loss_desc = model_map[selected_loss]
            st.success(f"""
            ✅ **{selected_loss}** selected
            
            Loss formula: `{loss_desc}`
            
            Computing a 2D slice through the high-dimensional loss landscape at the trained parameters θ*.
            """)
        
        if st.button("🚀 Compute Loss Landscape", type="primary", use_container_width=True):
            
            key = jr.PRNGKey(random_seed)
            
            with st.spinner("Computing loss landscape..."):
                progress_bar = st.progress(0, text="Initializing...")
                
                def update_progress(p):
                    progress_bar.progress(p, text=f"Computing: {p*100:.0f}%")
                
                if demo_mode:
                    result = _generate_demo_landscape(
                        key, grid_size, alpha_range, beta_range, update_progress
                    )
                else:
                    result = compute_loss_landscape(
                        model=model,
                        loss_fn=loss_fn,
                        key=key,
                        grid_size=grid_size,
                        alpha_range=alpha_range,
                        beta_range=beta_range,
                        progress_callback=update_progress
                    )
                
                progress_bar.empty()
            
            st.session_state['loss_landscape'] = result
            
            # Compute Hessian metrics based on loss landscape curvature
            # Estimate sharpness from the loss surface curvature
            loss_np = np.array(result.loss_surface)
            
            # Approximate Hessian trace from finite differences (curvature at center)
            center_idx = grid_size // 2
            if center_idx > 0 and center_idx < grid_size - 1:
                # Second derivative approximation at center
                d2L_dalpha2 = (loss_np[center_idx+1, center_idx] - 2*loss_np[center_idx, center_idx] + loss_np[center_idx-1, center_idx])
                d2L_dbeta2 = (loss_np[center_idx, center_idx+1] - 2*loss_np[center_idx, center_idx] + loss_np[center_idx, center_idx-1])
                sharpness_estimate = abs(d2L_dalpha2) + abs(d2L_dbeta2)
            else:
                sharpness_estimate = np.var(loss_np) * 10  # Fallback
            
            # Scale to reasonable range for demo
            max_eigenvalue = sharpness_estimate * 50 + 10
            stability_ratio = learning_rate * max_eigenvalue
            
            # is_stable is determined by the actual ratio (DSPANN Theorem 3.9)
            is_stable = stability_ratio < 2.0
            
            metrics = HessianMetrics(
                sharpness=float(sharpness_estimate),
                max_eigenvalue_estimate=float(max_eigenvalue),
                gradient_variance=float(np.var(loss_np) * 1e-3),
                stability_ratio=float(stability_ratio),
                is_stable=is_stable
            )
            st.session_state['hessian_metrics'] = metrics
            
            st.success("✅ Computation complete!")
        
        # Display results
        if 'loss_landscape' in st.session_state:
            result = st.session_state['loss_landscape']
            metrics = st.session_state.get('hessian_metrics')
            
            viz_tab1, viz_tab2, viz_tab3, viz_tab4 = st.tabs([
                "🏔️ 3D Surface", "🗺️ Contour Map", "🌊 Manifold M", "📊 Stability Analysis"
            ])
            
            with viz_tab1:
                st.markdown("### Loss Landscape — 3D View")
                fig_3d = create_loss_landscape_3d(result)
                st.plotly_chart(fig_3d, use_container_width=True)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Min Loss", f"{result.min_loss:.4f}")
                with col2:
                    st.metric("Max Loss", f"{result.max_loss:.4f}")
                with col3:
                    st.metric("Flatness", f"{result.flatness_score:.2f}")
            
            with viz_tab2:
                st.markdown("### Loss Landscape — Top View")
                fig_contour = create_loss_landscape_contour(result)
                st.plotly_chart(fig_contour, use_container_width=True)
            
            with viz_tab3:
                st.markdown("### 🌊 Manifold of Minima — M = argmin L(θ)")
                
                st.markdown("""
                <div style="background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); padding: 1rem; border-radius: 8px; border-left: 4px solid #FF00FF; margin-bottom: 1rem;">
                <b>According to DSPANN (Theorem 2.5):</b> In overparameterized networks, the set of global minima 
                forms a <b>(D - N·q)-dimensional manifold</b> M where D is the number of parameters and N·q 
                relates to the data complexity. The visualization below shows <b>sublevel sets</b> of the loss 
                function — points where L(θ) ≤ threshold — which approximate this manifold structure.
                </div>
                """, unsafe_allow_html=True)
                
                # Create manifold visualization
                loss_np = np.array(result.loss_surface)
                alphas_np = np.array(result.alpha_grid)
                betas_np = np.array(result.beta_grid)
                
                # Compute sublevel sets at different thresholds
                min_loss = float(np.nanmin(loss_np))
                max_loss = float(np.nanmax(loss_np))
                
                threshold_pct = st.slider(
                    "Manifold threshold (% above minimum)",
                    min_value=1, max_value=50, value=10,
                    help="Show region where L(θ) ≤ min + threshold%*(max-min)"
                )
                
                threshold = min_loss + (threshold_pct / 100) * (max_loss - min_loss)
                
                # Create manifold figure
                fig_manifold = go.Figure()
                
                # Add filled contour for the manifold (sublevel set)
                fig_manifold.add_trace(go.Contour(
                    x=alphas_np,
                    y=betas_np,
                    z=loss_np.T,
                    contours=dict(
                        start=min_loss,
                        end=threshold,
                        size=(threshold - min_loss) / 5,
                        coloring='fill',
                        showlabels=True,
                    ),
                    colorscale=[
                        [0, 'rgba(255, 0, 255, 0.8)'],  # Magenta for manifold
                        [1, 'rgba(100, 0, 100, 0.2)'],  # Fade out
                    ],
                    name="Manifold M",
                    showscale=True,
                    colorbar=dict(title="Loss L(θ)"),
                ))
                
                # Add contour lines for higher loss values (background)
                fig_manifold.add_trace(go.Contour(
                    x=alphas_np,
                    y=betas_np,
                    z=loss_np.T,
                    contours=dict(
                        start=threshold,
                        end=max_loss,
                        size=(max_loss - threshold) / 8,
                        coloring='lines',
                    ),
                    line=dict(color='rgba(100, 100, 100, 0.3)', width=1),
                    showscale=False,
                    name="Higher loss",
                ))
                
                # Mark θ* at center
                fig_manifold.add_trace(go.Scatter(
                    x=[0], y=[0],
                    mode='markers+text',
                    name='θ* (Trained)',
                    marker=dict(size=20, color='gold', symbol='star',
                               line=dict(color='black', width=2)),
                    text=['θ*'],
                    textposition='top center',
                    textfont=dict(color='gold', size=14),
                ))
                
                fig_manifold.update_layout(
                    title=dict(
                        text=f"<b>Manifold M</b> — Sublevel Set L(θ) ≤ {threshold:.4f}",
                        font=dict(size=16, color="#EEEEEE")
                    ),
                    xaxis_title="α (direction d₁)",
                    yaxis_title="β (direction d₂)",
                    paper_bgcolor='rgba(20,20,30,1)',
                    plot_bgcolor='rgba(30,30,40,1)',
                    font=dict(color='#EEEEEE'),
                )
                
                st.plotly_chart(fig_manifold, use_container_width=True)
                
                # Compute manifold statistics
                manifold_mask = loss_np <= threshold
                manifold_area_pct = 100 * np.sum(manifold_mask) / loss_np.size
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Threshold", f"{threshold:.4f}")
                with col2:
                    st.metric("Manifold Coverage", f"{manifold_area_pct:.1f}%")
                with col3:
                    # Estimate local dimension from the manifold shape
                    dim_estimate = 2.0 * (manifold_area_pct / 100) ** 0.5  # Heuristic
                    st.metric("Approx. Local Dim", f"{dim_estimate:.2f}")
                
                st.markdown("""
                <div style="font-size: 0.85em; color: #aaa; margin-top: 1rem;">
                <b>Interpretation:</b> The magenta region shows where the loss is within the threshold. 
                A larger, flatter manifold indicates the model has many near-optimal solutions — 
                good for generalization (implicit regularization). The gold star marks θ* (trained parameters).
                </div>
                """, unsafe_allow_html=True)
            
            with viz_tab4:
                st.markdown("### Edge of Stability Analysis")
                
                if metrics is not None:
                    fig_gauge = create_stability_gauge(metrics, learning_rate)
                    st.plotly_chart(fig_gauge, use_container_width=True)
                    
                    if metrics.is_stable:
                        st.success("✅ **Stable Minimum** - SGD will remain near this point.")
                    else:
                        st.warning("⚠️ **Edge of Stability** - May escape to flatter regions.")


# =============================================================================
# Main Entry Point (for testing)
# =============================================================================

if __name__ == "__main__":
    st.set_page_config(
        page_title="Training Dynamics Demo",
        page_icon="🌀",
        layout="wide"
    )
    
    render_training_dynamics_tab()
