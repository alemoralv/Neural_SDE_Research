"""
Market Module - CDE and Data Processing
========================================

This module provides:
- Controlled Differential Equation (CDE) implementations for market data
- Path signature computation and interpolation
- Market data loading and preprocessing utilities
- Stock data fetching from Yahoo Finance
- Volatility surface construction

The CDE approach follows the Neural CDE formulation where the control path
X(t) drives the hidden state h(t) through:

    dh(t) = f_θ(h(t)) dX(t)

where f_θ is a neural network parameterizing the vector field.
"""

from src.market.cde import (
    CDEVectorField,
    MarketCDE,
    MarketEncoder,
    NeuralCDE,
    create_cde_interpolation,
)
from src.market.data import (
    MarketDataLoader,
    compute_returns,
    normalize_paths,
)
from src.market.data_generator import (
    SCENARIO_PARAMS,
    TENOR_TO_YEARS,
    TENORS,
    DataGeneratorConfig,
    # Configuration
    OUParameters,
    # Stress Scenarios
    StressScenario,
    StressScenarioType,
    compute_dataset_statistics,
    generate_dataset,
    generate_f_tiie_curve,
    get_ftiie_panel,
    get_tiie28_series,
    load_dataset,
    save_dataset,
    # Simulation
    simulate_ou_process,
    simulate_ou_with_regime_shift,
    simulate_scenario,
)
from src.market.signatures import (
    compute_signature,
    signature_kernel,
)
from src.market.stock_data import (
    StockDataset,
    add_ragged_mask,
    create_multi_asset_dataset,
    create_train_test_split,
    denormalize_predictions,
    download_stock_data,
    generate_synthetic_stock_data,
    prepare_for_neural_sde,
)


__all__ = [
    # CDE components
    "CDEVectorField",
    "MarketCDE",
    "MarketEncoder",
    "NeuralCDE",
    "create_cde_interpolation",
    # Data utilities
    "MarketDataLoader",
    "normalize_paths",
    "compute_returns",
    # Signature utilities
    "compute_signature",
    "signature_kernel",
    # Stress Scenarios
    "StressScenario",
    "StressScenarioType",
    "SCENARIO_PARAMS",
    # Data generation configuration
    "OUParameters",
    "DataGeneratorConfig",
    "TENORS",
    "TENOR_TO_YEARS",
    # Simulation functions
    "simulate_ou_process",
    "simulate_ou_with_regime_shift",
    "simulate_scenario",
    "generate_f_tiie_curve",
    "generate_dataset",
    "save_dataset",
    "load_dataset",
    "get_tiie28_series",
    "get_ftiie_panel",
    "compute_dataset_statistics",
    # Stock data utilities
    "StockDataset",
    "download_stock_data",
    "prepare_for_neural_sde",
    "add_ragged_mask",
    "create_train_test_split",
    "denormalize_predictions",
    "create_multi_asset_dataset",
    "generate_synthetic_stock_data",
]
