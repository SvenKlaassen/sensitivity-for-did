"""Plot of RV_mu/RVa_mu robustness values against event time.

Consumes the frames from
:func:`~did_sensitivity.sensitivity.robustness.robustness_values` (cellwise)
and
:func:`~did_sensitivity.sensitivity.robustness.aggregated_robustness_values`
(event-study aggregate) -- no re-fit, no re-derivation. One line per cohort
(categorical color, fixed slot order) plus the event-study aggregate (dashed,
neutral ink), all against event time on a shared x axis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from ._style import CATEGORICAL, INK_SECONDARY, style_context

__all__ = ["plot_robustness_values"]

_VALUE_LABELS = {
    "rv_mu": r"$RV_\mu$",
    "rva_mu": r"$RVa_\mu$",
}


def plot_robustness_values(
    rv_cellwise: pd.DataFrame,
    rv_agg: pd.DataFrame,
    value: str = "rv_mu",
    *,
    ax=None,
    xlabel: str = "Event time",
    title: str | None = None,
):
    """Cellwise and aggregated robustness values against event time.

    One line per cohort ``g`` (categorical color, markers, connecting that
    cohort's cells in ascending event time ``t_eval - g``) plus the
    event-study aggregate (dashed, neutral ink, against its own
    ``aggregation`` horizon) on the same axis.

    Parameters
    ----------
    rv_cellwise : pandas.DataFrame
        Output of ``robustness_values``: ``g, t_pre, t_eval, theta, rv_mu,
        rva_mu``.
    rv_agg : pandas.DataFrame
        Output of ``aggregated_robustness_values``: ``aggregation, theta,
        rv_mu_agg, rva_mu_agg``.
    value : {"rv_mu", "rva_mu"}, default "rv_mu"
        Which robustness value to plot. ``rv_mu`` (point bound) and
        ``rva_mu`` (CI bound) are not on a common scale -- call this twice
        for one figure each rather than sharing an axis.
    ax : matplotlib.axes.Axes, optional
        Draw into an existing axis; a new figure is created otherwise.
    title : str, optional
        Figure title.

    Returns
    -------
    matplotlib.axes.Axes
    """
    if value not in _VALUE_LABELS:
        raise ValueError(f"value must be one of {list(_VALUE_LABELS)}, got {value!r}.")
    agg_col = f"{value}_agg"
    if agg_col not in rv_agg.columns:
        raise ValueError(f"rv_agg has no {agg_col!r} column.")

    cellwise = rv_cellwise.assign(event_time=rv_cellwise["t_eval"] - rv_cellwise["g"])
    cohorts = np.sort(cellwise["g"].unique())
    if len(cohorts) > len(CATEGORICAL):
        raise ValueError(
            f"{len(cohorts)} cohorts exceed the {len(CATEGORICAL)}-slot "
            "categorical palette; fold cohorts into a subset or facet instead "
            "of cycling colors."
        )
    agg = rv_agg.assign(aggregation=rv_agg["aggregation"].astype(float)).sort_values(
        "aggregation"
    )

    with style_context():
        if ax is None:
            _, ax = plt.subplots(figsize=(5.4, 3.3))
        for color, g in zip(CATEGORICAL, cohorts, strict=False):
            sub = cellwise[cellwise["g"] == g].sort_values("event_time")
            ax.plot(
                sub["event_time"], sub[value],
                marker="o", markersize=4, linewidth=1.5,
                color=color, label=f"$g = {g:g}$", zorder=3,
            )  # fmt: skip
        ax.plot(
            agg["aggregation"], agg[agg_col],
            marker="D", markersize=4, linewidth=1.8, linestyle="--",
            color=INK_SECONDARY, label="Event-study aggregate", zorder=4,
        )  # fmt: skip

        ticks = np.union1d(
            cellwise["event_time"].to_numpy(), agg["aggregation"].to_numpy()
        )
        ax.set_xticks(ticks)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(_VALUE_LABELS[value])
        ax.set_ylim(bottom=0.0)
        if title:
            ax.set_title(title)
        ax.legend(loc="best")
    return ax
