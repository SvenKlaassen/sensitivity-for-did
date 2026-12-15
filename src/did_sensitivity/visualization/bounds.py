"""Application-ready plots of sensitivity bounds from estimation-output frames.

These functions consume only the frames returned by the estimation layer
(:func:`~did_sensitivity.sensitivity.cellwise_bounds`,
:func:`~did_sensitivity.sensitivity.aggregated_bounds` or
``CellwiseResult.aggregate``) -- the same frames a real-data application
produces from posited ``(mu2, rho, R2_y)`` scalars via
:func:`~did_sensitivity.sensitivity.normalize_sensitivity`. No data generation
and no oracle inputs; truth markers for simulation studies are a separate,
optional overlay (:func:`overlay_true_effects`).

Encoding, per unit (event time or cell): the short point estimate with its
standard CI (gray, left), and the sensitivity view (blue, right) -- a light
bar for the identified set ``[theta_lower, theta_upper]`` nested inside the
darker whisker for the sensitivity CI ``[ci_lower, ci_upper]``. The cellwise
plot stacks one row per cohort ``g`` over a shared evaluation-period x axis
(``t_pre`` is implied by the cell grid, so it is dropped from the display).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from ._style import (
    AXIS,
    BAND_COLOR,
    CI_COLOR,
    INK_SECONDARY,
    MUTED,
    TRUTH_COLOR,
    style_context,
)

__all__ = ["overlay_true_effects", "plot_cellwise_bounds", "plot_eventstudy_bounds"]

_OFFSET = 0.16  # horizontal split between the standard and the sensitivity view


def _estimand_block(df: pd.DataFrame, estimand: str) -> dict[str, np.ndarray]:
    """The ``{e}_``-prefixed bound columns of one estimand, as float arrays."""
    prefix = estimand.lower() + "_"
    cols = ("theta_lower", "theta_upper", "ci_lower", "ci_upper",
            "std_ci_lower", "std_ci_upper")  # fmt: skip
    missing = [c for c in cols if prefix + c not in df.columns]
    if missing:
        raise ValueError(
            f"bounds frame has no {[prefix + c for c in missing]} columns -- "
            f"expected the prefixed wide schema for estimand={estimand!r}."
        )
    return {c: df[prefix + c].to_numpy(dtype=float) for c in cols}


def _draw_bounds(ax, x: np.ndarray, block: dict[str, np.ndarray]) -> None:
    """One bounds column per position: standard CI left, sensitivity right."""
    theta_s = 0.5 * (block["theta_lower"] + block["theta_upper"])
    ax.axhline(0.0, color=AXIS, linewidth=0.8, zorder=1)
    ax.errorbar(
        x - _OFFSET,
        theta_s,
        yerr=(theta_s - block["std_ci_lower"], block["std_ci_upper"] - theta_s),
        fmt="o",
        markersize=3.5,
        color=INK_SECONDARY,
        ecolor=INK_SECONDARY,
        elinewidth=1.2,
        capsize=2.0,
        zorder=3,
        label="Point estimate (standard CI)",
    )
    ax.vlines(
        x + _OFFSET,
        block["ci_lower"],
        block["ci_upper"],
        color=CI_COLOR,
        linewidth=1.2,
        zorder=2,
        label="Sensitivity CI",
    )
    for end in (block["ci_lower"], block["ci_upper"]):
        ax.plot(x + _OFFSET, end, marker="_", markersize=5, linestyle="none",
                color=CI_COLOR, zorder=2)  # fmt: skip
    ax.vlines(
        x + _OFFSET,
        block["theta_lower"],
        block["theta_upper"],
        color=BAND_COLOR,
        linewidth=5.0,
        zorder=3,
        label="Identified set",
    )


def _reference_period(t_pre: np.ndarray, t_eval: np.ndarray) -> float | None:
    """The cohort's baseline period, if it is one period and carries no cell.

    Under a universal base period all cells of a cohort share one ``t_pre`` and
    none evaluates it. A varying base period gives several values, or one that
    is already estimated, and returns ``None``.
    """
    base = np.unique(t_pre)
    if base.size != 1 or np.any(np.isclose(t_eval, base[0])):
        return None
    return float(base[0])


def _draw_reference(ax, x0: float, *, label: bool = True) -> None:
    """Hollow zero marker: the baseline is normalized, not missing."""
    ax.plot(
        x0, 0.0, marker="o", markersize=3.5, linestyle="none",
        markerfacecolor="none", markeredgecolor=INK_SECONDARY, markeredgewidth=1.0,
        zorder=3, label="Reference period (normalized)" if label else "_nolegend_",
    )  # fmt: skip


def _finish(ax, x, *, estimand, xlabel, title, ticks=None):
    ax.set_xticks(np.asarray(x if ticks is None else ticks, dtype=float))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"{estimand} effect")
    if title:
        ax.set_title(title)
    _refresh_figure_legend(ax.figure, ax)
    ax._bounds_x = np.asarray(x, dtype=float)  # default overlay positions
    return ax


def plot_eventstudy_bounds(
    agg_df: pd.DataFrame,
    estimand: str = "ATT",
    *,
    ax=None,
    xlabel: str = "Event time",
    title: str | None = None,
    reference: float | None = -1.0,
):
    """Event-study point estimates, standard CIs and sensitivity bounds.

    Parameters
    ----------
    agg_df : pandas.DataFrame
        Aggregated bounds frame (``aggregated_bounds`` /
        ``CellwiseResult.aggregate``): ``aggregation`` column (numeric event
        times) plus the ``{e}_``-prefixed bound columns.
    estimand : str, default "ATT"
        Which prefixed column block to plot.
    ax : matplotlib.axes.Axes, optional
        Draw into an existing axis; a new figure is created otherwise.
    reference : float or None, default -1.0
        Event time of the normalized baseline, drawn as a zero marker. Skipped
        when the frame already estimates it; ``None`` turns it off.

    Returns
    -------
    matplotlib.axes.Axes
        The axis (figure via ``ax.figure``); x positions are stored on the
        axis for :func:`overlay_true_effects`, whose values must follow the
        plotted (ascending event-time) order.
    """
    # doubleml's aggregation labels may be strings -- sort numerically.
    agg_df = agg_df.assign(aggregation=agg_df["aggregation"].astype(float)).sort_values(
        "aggregation"
    )
    block = _estimand_block(agg_df, estimand)
    x = agg_df["aggregation"].to_numpy(dtype=float)
    ticks = x
    with style_context():
        if ax is None:
            _, ax = plt.subplots(figsize=(5.4, 3.3))
        _draw_bounds(ax, x, block)
        # Universal base period: no cell sits at `reference`, so mark it as a zero.
        if reference is not None and not np.any(np.isclose(x, reference)):
            _draw_reference(ax, float(reference))
            ticks = np.sort(np.append(x, float(reference)))
        return _finish(
            ax, x, estimand=estimand, xlabel=xlabel, title=title, ticks=ticks
        )


def _refresh_figure_legend(fig, axes) -> None:
    """(Re)build the single figure-level legend, deduped over the given axes."""
    for legend in list(fig.legends):
        legend.remove()
    handles: list = []
    labels: list[str] = []
    for panel in np.atleast_1d(axes).ravel():
        for handle, label in zip(*panel.get_legend_handles_labels(), strict=True):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    fig.legend(handles, labels, loc="outside lower center", ncols=2)


def plot_cellwise_bounds(
    bounds_df: pd.DataFrame,
    estimand: str = "ATT",
    *,
    axes=None,
    xlabel: str = "Evaluation period $t_1$",
    title: str | None = None,
):
    """Per-cell variant of :func:`plot_eventstudy_bounds`, one row per cohort.

    ``bounds_df`` is the cellwise bounds frame (``cellwise_bounds`` /
    ``CellwiseResult.bounds``) keyed by ``g, t_pre, t_eval``. Rows of the
    single-column grid are cohorts ``g`` (ascending) over a shared
    evaluation-period x axis; the dotted vertical line marks each cohort's
    treatment start.

    Parameters
    ----------
    bounds_df : pandas.DataFrame
        Cellwise bounds frame with the ``{e}_``-prefixed bound columns.
    estimand : str, default "ATT"
        Which prefixed column block to plot.
    axes : sequence of matplotlib.axes.Axes, optional
        Draw into existing axes (one per cohort, ascending ``g``); a new
        figure is created otherwise.

    Returns
    -------
    numpy.ndarray of matplotlib.axes.Axes
        One axis per cohort (figure via ``axes[0].figure``); per-axis x
        positions and canonical-order row indices are stored for
        :func:`overlay_true_effects`, whose values must follow the canonical
        ``(g, t_pre, t_eval)`` cell order.
    """
    bounds_df = bounds_df.sort_values(["g", "t_pre", "t_eval"]).reset_index(drop=True)
    block = _estimand_block(bounds_df, estimand)
    g_arr = bounds_df["g"].to_numpy(dtype=float)
    t_pre = bounds_df["t_pre"].to_numpy(dtype=float)
    t_eval = bounds_df["t_eval"].to_numpy(dtype=float)
    groups = np.unique(g_arr)
    refs: list[float] = []
    with style_context():
        if axes is None:
            _, axs = plt.subplots(
                len(groups),
                1,
                sharex=True,
                sharey=True,
                figsize=(5.4, 1.9 * len(groups) + 0.5),
                squeeze=False,
            )
            axes = axs[:, 0]
        else:
            axes = np.asarray(axes).ravel()
        fig = axes[0].figure
        for ax, g in zip(axes, groups, strict=True):
            idx = np.flatnonzero(g_arr == g)
            x = t_eval[idx]
            vline = {"linestyle": ":", "linewidth": 0.8, "color": MUTED}
            if ax is axes[0]:
                vline["label"] = "Treatment start"
            ax.axvline(g - 0.5, **vline)
            _draw_bounds(ax, x, {k: v[idx] for k, v in block.items()})
            # Universal base period: the cohort's own baseline carries no cell,
            # so mark it as a zero rather than leaving a hole on the axis.
            ref = _reference_period(t_pre[idx], x)
            if ref is not None:
                _draw_reference(ax, ref, label=not refs)
                refs.append(ref)
            ax.set_ylabel(f"$g = {g:g}$")
            ax._bounds_x = x  # default overlay positions
            ax._bounds_idx = idx  # canonical-order rows shown on this axis
        span = np.concatenate([t_eval, np.asarray(refs, dtype=float)])
        axes[0].set_xticks(
            np.arange(int(np.floor(span.min())), int(np.ceil(span.max())) + 1)
        )
        axes[-1].set_xlabel(xlabel)
        fig.supylabel(f"{estimand} effect")
        if title:
            fig.suptitle(title)
        _refresh_figure_legend(fig, axes)
    return axes


def overlay_true_effects(
    ax,
    values,
    *,
    x=None,
    label: str = "True effect",
    color: str = TRUTH_COLOR,
):
    """Overlay true-effect markers onto a bounds plot (simulation-only step).

    ``ax`` is the axis returned by :func:`plot_eventstudy_bounds` (``values``
    in ascending event-time order) or the axes array returned by
    :func:`plot_cellwise_bounds` (``values`` in canonical cell order, split
    per cohort row via the stored indices). ``x`` overrides the stored
    positions in the single-axis case.
    """
    values = np.asarray(values, dtype=float)
    single = hasattr(ax, "plot")
    axes = [ax] if single else list(np.asarray(ax).ravel())
    with style_context():
        for panel in axes:
            pos = x if single and x is not None else getattr(panel, "_bounds_x", None)
            if pos is None:
                raise ValueError(
                    "no stored x positions on this axis -- pass x= explicitly."
                )
            idx = None if single else panel._bounds_idx
            vals = values if idx is None else values[idx]
            panel.plot(pos, vals, linestyle="none", marker="D", markersize=4,
                       color=color, zorder=4, label=label)  # fmt: skip
        if single:
            _refresh_figure_legend(ax.figure, ax)
        else:
            _refresh_figure_legend(axes[0].figure, axes)
    return ax
