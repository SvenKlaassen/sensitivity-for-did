"""Helpers for the empirical application (``applications/dobkin/``)."""

from .catboost_utils import (
    CATBOOST_FORCED_KEYS,
    catboost_base_kwargs,
    catboost_role_kwargs,
)
from .diagnostics import (
    common_support,
    covariate_balance,
    extract_cell_diagnostics,
    plot_covariate_balance,
    plot_propensity_overlap,
)
from .nuisance_performance import (
    aggregation_cell_weights,
    mz_r2_without_covariate,
    nuisance_performance_comparison_table,
    nuisance_performance_table,
    outcome_difference_r2_by_aggregate,
    outcome_difference_r2_eventtime_table,
    summarize_nuisance_performance,
)
from .results_tables import (
    cellwise_estimates_frame,
    cellwise_estimates_table,
    eventstudy_estimates_frame,
    eventstudy_estimates_table,
)

__all__ = [
    "CATBOOST_FORCED_KEYS",
    "aggregation_cell_weights",
    "catboost_base_kwargs",
    "catboost_role_kwargs",
    "cellwise_estimates_frame",
    "cellwise_estimates_table",
    "common_support",
    "covariate_balance",
    "eventstudy_estimates_frame",
    "eventstudy_estimates_table",
    "extract_cell_diagnostics",
    "mz_r2_without_covariate",
    "nuisance_performance_comparison_table",
    "nuisance_performance_table",
    "outcome_difference_r2_by_aggregate",
    "outcome_difference_r2_eventtime_table",
    "plot_covariate_balance",
    "plot_propensity_overlap",
    "summarize_nuisance_performance",
]
