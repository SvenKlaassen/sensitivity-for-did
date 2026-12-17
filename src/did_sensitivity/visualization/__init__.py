"""Figure and table generation.

``bounds`` and ``robustness`` are application-ready (consume estimation output only);
``tables`` is simulation-only (consumes the coverage-sweep result CSVs).
"""

from ._style import save_figure
from .bounds import overlay_true_effects, plot_cellwise_bounds, plot_eventstudy_bounds
from .robustness import plot_robustness_values
from .tables import (
    aggregated_coverage_table,
    cellwise_coverage_table,
    covariate_r2_table,
    coverage_summary,
    coverage_summary_table,
)

__all__ = [
    "aggregated_coverage_table",
    "cellwise_coverage_table",
    "covariate_r2_table",
    "coverage_summary",
    "coverage_summary_table",
    "overlay_true_effects",
    "plot_cellwise_bounds",
    "plot_eventstudy_bounds",
    "plot_robustness_values",
    "save_figure",
]
