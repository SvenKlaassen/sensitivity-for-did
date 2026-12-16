"""Figure and table generation.

``bounds`` is application-ready (consumes estimation-output frames only);
``tables`` is simulation-only (consumes the coverage-sweep result CSVs).
"""

from ._style import save_figure
from .bounds import overlay_true_effects, plot_cellwise_bounds, plot_eventstudy_bounds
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
    "save_figure",
]
