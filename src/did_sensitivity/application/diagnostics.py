"""Overlap and covariate-balance diagnostics for a fitted ``DoubleMLDIDMulti``."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from did_sensitivity.sensitivity.cellwise import _cell_key, _extract_cell_predictions
from did_sensitivity.visualization._style import (
    AXIS,
    MUTED,
    SENS_COLOR,
    STD_COLOR,
    style_context,
)


def extract_cell_diagnostics(dml_did, k_idx: int) -> dict[str, np.ndarray]:
    """Cross-fitted propensity + raw covariates for cell `k_idx` (no refit).

    Extends `_extract_cell_predictions` with the cell's covariate subset
    `x` -- `model._x_data_subset` is built from the same `_data_subset`
    frame as `model._y_data_subset`/`_g_data_subset`, so it is already
    row-aligned with the `d`/`m_hat` arrays `_extract_cell_predictions`
    returns (as is its `unit_idx`, the units' positions among the sorted ids).

    `smpls` is the cell model's cross-fitting split of the first repetition,
    a list of `(train, test)` row-index arrays into the same cell rows, so a
    baseline can be cross-fitted on the folds `ml_g`/`ml_m` used.
    """
    model = dml_did.modellist[k_idx]
    pred = _extract_cell_predictions(dml_did, k_idx)
    pred["x"] = model._x_data_subset
    pred["smpls"] = model.smpls[0]
    return pred


_NEAR_ONE = 0.9


def common_support(
    cell_diagnostics: list[dict], gt_combinations: list[tuple[float, float, float]]
) -> pd.DataFrame:
    """Units outside the common support of the propensity score, per cell.

    ``lo`` is the smallest cross-fitted ``m_hat`` among the treated units of the
    cell and ``hi`` the largest among its control units. ``n_treated_above``
    counts treated units above ``hi``, for which no control unit has a
    comparable score, and ``n_control_below`` counts control units below ``lo``.
    Overlap for the ATT only concerns the first group. ``n_treated_near_one`` and
    ``n_control_near_one`` count the units with a score above ``_NEAR_ONE``.
    """
    rows = []
    for gt, diag in zip(gt_combinations, cell_diagnostics, strict=True):
        d = np.asarray(diag["d"], dtype=bool)
        m_hat = np.asarray(diag["m_hat"], dtype=float)
        lo, hi = m_hat[d].min(), m_hat[~d].max()
        g, t_pre, t_eval = _cell_key(gt)
        rows.append(
            {
                "g": g,
                "t_pre": t_pre,
                "t_eval": t_eval,
                "lo": lo,
                "hi": hi,
                "n_treated": int(d.sum()),
                "n_control": int((~d).sum()),
                "n_treated_above": int((m_hat[d] > hi).sum()),
                "n_control_below": int((m_hat[~d] < lo).sum()),
                "n_treated_near_one": int((m_hat[d] > _NEAR_ONE).sum()),
                "n_control_near_one": int((m_hat[~d] > _NEAR_ONE).sum()),
            }
        )
    return pd.DataFrame(rows)


def covariate_balance(
    x: np.ndarray, d: np.ndarray, m_hat: np.ndarray, x_cols: list[str]
) -> pd.DataFrame:
    """Unadjusted and ATT-IPW-adjusted SMD per covariate.

    Unadjusted SMD is the pooled-SD version (Austin, 2009):
    ``(mean_treated - mean_control) / sqrt((var_treated + var_control) / 2)``.
    The IPW-adjusted SMD recomputes the control mean with the ATT odds
    weight ``m_hat / (1 - m_hat)`` -- the same weight `estimand_cell`'s AIPW
    ATT score (``alpha_s``) applies to the control arm -- and keeps the same
    (unadjusted) pooled SD in the denominator, so both SMDs sit on a common
    scale. A rough IPW-only rebalancing check: the outcome-regression
    augmentation in AIPW acts on Y, not X, so it has no analogue here.
    """
    d = np.asarray(d, dtype=bool)
    x1, x0 = x[d], x[~d]
    mean1, mean0 = x1.mean(axis=0), x0.mean(axis=0)
    pooled_sd = np.sqrt((x1.var(axis=0, ddof=1) + x0.var(axis=0, ddof=1)) / 2.0)
    m0 = np.clip(m_hat[~d], 1e-6, 1.0 - 1e-6)
    mean0_ipw = np.average(x0, axis=0, weights=m0 / (1.0 - m0))
    return pd.DataFrame(
        {
            "covariate": x_cols,
            "mean_treated": mean1,
            "mean_control": mean0,
            "mean_control_ipw": mean0_ipw,
            "smd": (mean1 - mean0) / pooled_sd,
            "smd_ipw": (mean1 - mean0_ipw) / pooled_sd,
        }
    )


def _cell_panels(gt_combinations, *, xlabel: str, title: str | None):
    """One row of panels per cohort, one panel per cell: ``(fig, axes of the cells)``.

    The x label sits on the lowest panel of each column, which keeps it apart
    from a figure legend below the panels.
    """
    cohorts = np.array([float(gt[0]) for gt in gt_combinations])
    groups, rows = np.unique(cohorts, return_inverse=True)
    cols = np.array([int((rows[:k] == row).sum()) for k, row in enumerate(rows)])
    fig, grid = plt.subplots(
        len(groups),
        cols.max() + 1,
        figsize=(3.2 * (cols.max() + 1), 2.3 * len(groups)),
        squeeze=False,
    )
    for ax in grid.ravel():
        ax.axis("off")
    axes = [grid[row, col] for row, col in zip(rows, cols, strict=True)]
    for ax, row, col, (g, t_pre, t_eval) in zip(
        axes, rows, cols, gt_combinations, strict=True
    ):
        ax.axis("on")
        ax.set_title(f"$g={g:.0f}$, $t_0={t_pre:.0f}$, $t_1={t_eval:.0f}$")
        if row == rows[cols == col].max():
            ax.set_xlabel(xlabel)
    if title:
        fig.suptitle(title)
    return fig, axes


def plot_propensity_overlap(
    cell_diagnostics: list[dict[str, np.ndarray]],
    gt_combinations: list[tuple[float, float, float]],
    *,
    title: str | None = None,
):
    """Histograms of the cross-fitted propensity by treatment status, per cell."""
    bins = np.linspace(0.0, 1.0, 21)
    with style_context():
        fig, axes = _cell_panels(
            gt_combinations, xlabel=r"Propensity score $\hat p_k(X)$", title=title
        )
        for ax, diag in zip(axes, cell_diagnostics, strict=True):
            d = diag["d"].astype(bool)
            counts = f"{d.sum()} treated, {(~d).sum()} control units"
            for arm, color, label in (
                (~d, STD_COLOR, "Control group"),
                (d, SENS_COLOR, "Treated cohort"),
            ):
                ax.hist(
                    diag["m_hat"][arm], bins=bins, color=color, alpha=0.5,
                    density=True, label=label,
                )  # fmt: skip
            ax.set_title(f"{ax.get_title()}\n{counts}")
            ax.set_xlim(0.0, 1.0)
        fig.supylabel("Density")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=2)
    return fig


def plot_covariate_balance(
    cell_diagnostics: list[dict[str, np.ndarray]],
    gt_combinations: list[tuple[float, float, float]],
    x_labels: list[str],
    *,
    title: str | None = None,
):
    """Standardized mean differences per covariate and cell, see `covariate_balance`.

    Open markers are without weighting, filled markers with the control weights
    of the ATT score. The shaded band is ``[-0.1, 0.1]``.
    """
    y_pos = np.arange(len(x_labels))
    with style_context():
        fig, axes = _cell_panels(
            gt_combinations, xlabel="Standardized mean difference", title=title
        )
        for ax, diag in zip(axes, cell_diagnostics, strict=True):
            bal = covariate_balance(diag["x"], diag["d"], diag["m_hat"], x_labels)
            ax.axvspan(-0.1, 0.1, color=MUTED, alpha=0.15, zorder=0)
            ax.axvline(0.0, color=AXIS, lw=0.8, zorder=1)
            ax.hlines(y_pos, bal["smd"], bal["smd_ipw"], color=MUTED, lw=0.8, zorder=2)
            ax.scatter(
                bal["smd"], y_pos, facecolors="none", edgecolors=STD_COLOR,
                s=22, zorder=3, label="Without weighting",
            )  # fmt: skip
            ax.scatter(
                bal["smd_ipw"], y_pos, color=SENS_COLOR, s=22, zorder=4,
                label="With weighting",
            )  # fmt: skip
            first_col = ax.get_subplotspec().is_first_col()
            ax.set_yticks(y_pos, x_labels if first_col else [], fontsize=7)
            ax.invert_yaxis()
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=2)
    return fig
