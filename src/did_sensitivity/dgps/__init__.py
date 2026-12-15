"""Data generating processes (DGPs) for DiD simulations."""

from .dgp_confounded_did import (
    DEFAULT_X_COLS,
    counterfactual_ite,
    expected_loading_amplitude,
    loading_amplitudes,
    loading_basis,
    long_group_probabilities,
    make_confounded_did_data,
)

__all__ = [
    "DEFAULT_X_COLS",
    "counterfactual_ite",
    "expected_loading_amplitude",
    "loading_amplitudes",
    "loading_basis",
    "long_group_probabilities",
    "make_confounded_did_data",
]
