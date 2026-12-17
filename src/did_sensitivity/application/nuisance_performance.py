"""Cross-fitted predictive performance of the nuisance learners of one fit."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import log_loss

from ..sensitivity.utils import latent_index_r2

# Propensity predictions are clipped to [_PS_EPS, 1 - _PS_EPS] before the probit
# transform of the McKelvey--Zavoina R2, so that Phi^{-1} stays finite. A
# numerical guard only: it does not bind for predictions inside (0, 1).
_PS_EPS = 1e-6


def nuisance_performance_table(
    cell_diagnostics: list[dict[str, np.ndarray]],
    gt_combinations: list[tuple[float, float, float]],
) -> pd.DataFrame:
    """Per-cell cross-fitted loss and R2 of the outcome regression and propensity.

    Reads the out-of-fold predictions of ``extract_cell_diagnostics``, so
    nothing is refitted. ``norm_rmse_g1``/``norm_rmse_g0`` (RMSE over the
    standard deviation of ``Delta Y`` in the arm) and ``norm_logloss_m``
    (log-loss over the entropy of the cohort share) are the tuning losses.

    The R2 columns use the definitions of the simulation study. Values below
    zero, where the predictions are worse than the cell mean or the cohort
    share, are set to zero.

    - ``r2_dy_dx`` -- ``R^2_{Delta Y ~ D,X}`` of the outcome regression
      ``D g_hat1 + (1-D) g_hat0``, relative to the cell mean;
    - ``r2_dy_d`` -- ``R^2_{Delta Y ~ D}``, each test fold predicted by its arm's
      mean on the training folds. It equals ``r2_dy_dx`` of a constant learner;
    - ``partial_r2_dy_x_d`` -- partial R2 of ``X`` given ``D``,
      ``1 - SSR_{D,X} / SSR_D``;
    - ``pseudo_r2_m`` -- McFadden pseudo-R2 of the propensity;
    - ``mz_r2_m`` -- McKelvey--Zavoina R2 of the propensity
      (:func:`~did_sensitivity.sensitivity.utils.latent_index_r2`).

    The sums of squares ``sst_dy``, ``ssr_dy_d`` and ``ssr_dy_dx`` are kept so
    that :func:`summarize_nuisance_performance` can pool over cells.
    """
    rows = []
    for (g, t_pre, t_eval), diag in zip(gt_combinations, cell_diagnostics, strict=True):
        d = diag["d"].astype(bool)
        y = diag["y"]

        sst_dy = float(np.sum((y - y.mean()) ** 2))
        ssr_dy_d = float(np.sum((y - _crossfit_arm_means(y, d, diag["smpls"])) ** 2))
        g_hat_d = np.where(d, diag["g_hat1"], diag["g_hat0"])
        ssr_dy_dx = float(np.sum((y - g_hat_d) ** 2))

        y1, pred1 = y[d], diag["g_hat1"][d]
        rmse_g1 = float(np.sqrt(np.mean((pred1 - y1) ** 2)))
        null_g1 = float(np.std(y1))
        norm_rmse_g1 = rmse_g1 / null_g1

        y0, pred0 = y[~d], diag["g_hat0"][~d]
        rmse_g0 = float(np.sqrt(np.mean((pred0 - y0) ** 2)))
        null_g0 = float(np.std(y0))
        norm_rmse_g0 = rmse_g0 / null_g0

        member = d.astype(int)
        logloss_m = float(log_loss(member, diag["m_hat"], labels=[0, 1]))
        p = float(np.mean(member))
        null_m = float(-(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)))
        norm_logloss_m = logloss_m / null_m

        rows.append(
            {
                "g": g,
                "t_pre": t_pre,
                "t_eval": t_eval,
                "n_treated": int(d.sum()),
                "n_control": int((~d).sum()),
                "rmse_g1": rmse_g1,
                "rmse_g0": rmse_g0,
                "norm_rmse_g1": norm_rmse_g1,
                "norm_rmse_g0": norm_rmse_g0,
                "logloss_m": logloss_m,
                "norm_logloss_m": norm_logloss_m,
                "pseudo_r2_m": max(0.0, 1.0 - norm_logloss_m),
                "mz_r2_m": latent_index_r2(
                    member, np.clip(diag["m_hat"], _PS_EPS, 1.0 - _PS_EPS)
                ),
                "sst_dy": sst_dy,
                "ssr_dy_d": ssr_dy_d,
                "ssr_dy_dx": ssr_dy_dx,
                "r2_dy_d": max(0.0, 1.0 - ssr_dy_d / sst_dy),
                "r2_dy_dx": max(0.0, 1.0 - ssr_dy_dx / sst_dy),
                "partial_r2_dy_x_d": max(0.0, 1.0 - ssr_dy_dx / ssr_dy_d),
            }
        )
    return pd.DataFrame(rows)


def mz_r2_without_covariate(
    cell_diagnostics: list[dict[str, np.ndarray]],
    ml_m,
    column: int,
    *,
    ps_clip: float = 0.01,
) -> np.ndarray:
    """Per-cell McKelvey--Zavoina R2 of ``ml_m`` refitted without one covariate.

    ``column`` is the position of the covariate in ``diag["x"]``. Each cell is
    refitted on its own folds, and the scores are clipped to
    ``[ps_clip, 1 - ps_clip]``, doubleml's default.
    """
    values = []
    for diag in cell_diagnostics:
        x, d = np.delete(diag["x"], column, axis=1), diag["d"]
        m_hat = np.full(len(d), np.nan)
        for train, test in diag["smpls"]:
            fit = clone(ml_m).fit(x[train], d[train])
            m_hat[test] = fit.predict_proba(x[test])[:, 1]
        values.append(latent_index_r2(d, np.clip(m_hat, ps_clip, 1.0 - ps_clip)))
    return np.array(values)


def _crossfit_arm_means(y: np.ndarray, d: np.ndarray, smpls) -> np.ndarray:
    """Out-of-fold prediction of ``y`` by its arm's mean on the training folds."""
    pred = np.full(len(y), np.nan)
    for train, test in smpls:
        for arm in (True, False):
            pred[test[d[test] == arm]] = y[train[d[train] == arm]].mean()
    if np.isnan(pred).any():
        raise ValueError("smpls must cover every cell row exactly once")
    return pred


def aggregation_cell_weights(dml_did, aggregation: str = "eventstudy") -> np.ndarray:
    """Cell weights implied by a ``DoubleMLDIDMulti`` aggregation, summing to one.

    ``dml_did.aggregate(aggregation).aggregation_weights`` has one row of cell
    weights per aggregate (per event time for ``"eventstudy"``), each row
    summing to one. The returned weight of cell ``k`` is the average of its
    weights over the aggregates, so every aggregate counts equally and, for the
    event study, cell ``k`` enters with its within-event-time weight divided by
    the number of event times. Pre-treatment event times are included.
    """
    weights = np.asarray(
        dml_did.aggregate(aggregation).aggregation_weights, dtype=float
    )
    cell_weights = weights.mean(axis=0)
    return cell_weights / cell_weights.sum()


R2_DY_METRICS = ("r2_dy_d", "r2_dy_dx", "partial_r2_dy_x_d")


def outcome_difference_r2_by_aggregate(
    table: pd.DataFrame, dml_did, aggregation: str = "eventstudy"
) -> pd.DataFrame:
    """Outcome-difference R2s per aggregate (per event time for the event study).

    For every aggregate of ``dml_did.aggregate(aggregation)``, combines the
    cells with nonzero aggregation weight (rows of ``table``, aligned to
    ``dml_did.gt_combinations``) three ways, as in
    :func:`summarize_nuisance_performance`: ``<metric>_weighted`` with that
    aggregate's own weights (the cohort shares for an event time),
    ``<metric>_pooled`` as ``1 - sum SSR / sum SST`` over its cells, at least zero, and
    ``<metric>_mean`` as the simple mean over its cells. One row per
    aggregate, with ``aggregation`` (the aggregate's name, an event time as an
    integer where possible) and ``n_cells``.
    """
    agg = dml_did.aggregate(aggregation)
    weights = np.asarray(agg.aggregation_weights, dtype=float)
    if weights.shape[1] != len(table):
        raise ValueError("table must have one row per cell of dml_did")
    rows = []
    for name, w in zip(agg.aggregation_names, weights, strict=True):
        active = np.flatnonzero(w != 0.0)
        sub = table.iloc[active]
        w_active = w[active] / w[active].sum()
        sst, ssr_d, ssr_dx = (sub[c].sum() for c in ("sst_dy", "ssr_dy_d", "ssr_dy_dx"))
        pooled = {
            "r2_dy_d": 1.0 - ssr_d / sst,
            "r2_dy_dx": 1.0 - ssr_dx / sst,
            "partial_r2_dy_x_d": 1.0 - ssr_dx / ssr_d,
        }
        value = float(name)
        row = {
            "aggregation": int(value) if value.is_integer() else name,
            "n_cells": len(active),
        }
        for metric in R2_DY_METRICS:
            row[f"{metric}_weighted"] = float(np.dot(w_active, sub[metric]))
            row[f"{metric}_pooled"] = float(max(0.0, pooled[metric]))
            row[f"{metric}_mean"] = float(sub[metric].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_nuisance_performance(
    table: pd.DataFrame, cell_weights: np.ndarray | None = None
) -> dict[str, float]:
    """Averages of :func:`nuisance_performance_table` over the cells.

    ``ml_g_norm_rmse`` averages over cells and arms, the propensity measures
    over cells. The outcome R2s (``r2_dy_d``, ``r2_dy_dx``,
    ``partial_r2_dy_x_d``) are aggregated three ways, keyed
    ``<metric>_<aggregation>``:

    - ``mean`` -- simple mean of the per-cell values;
    - ``pooled`` -- ratio of sums over cells, ``1 - sum SSR / sum SST`` (for the
      partial R2, ``1 - sum SSR_{D,X} / sum SSR_D``), at least zero;
    - ``weighted`` -- mean weighted by ``cell_weights``
      (e.g. :func:`aggregation_cell_weights`), only if they are passed.
    """
    norm_rmse_g = pd.concat([table["norm_rmse_g0"], table["norm_rmse_g1"]])
    summary = {
        "ml_g_norm_rmse": float(norm_rmse_g.mean()),
        "ml_m_norm_logloss": float(table["norm_logloss_m"].mean()),
        "ml_m_pseudo_r2": float(table["pseudo_r2_m"].mean()),
        "ml_m_mz_r2": float(table["mz_r2_m"].mean()),
    }
    sst, ssr_d, ssr_dx = (table[c].sum() for c in ("sst_dy", "ssr_dy_d", "ssr_dy_dx"))
    pooled = {
        "r2_dy_d": 1.0 - ssr_d / sst,
        "r2_dy_dx": 1.0 - ssr_dx / sst,
        "partial_r2_dy_x_d": 1.0 - ssr_dx / ssr_d,
    }
    if cell_weights is not None:
        cell_weights = np.asarray(cell_weights, dtype=float)
        if cell_weights.shape != (len(table),):
            raise ValueError(
                f"cell_weights must have length {len(table)}, got {cell_weights.shape}"
            )
        cell_weights = cell_weights / cell_weights.sum()
    for metric in R2_DY_METRICS:
        summary[f"{metric}_mean"] = float(table[metric].mean())
        summary[f"{metric}_pooled"] = float(max(0.0, pooled[metric]))
        if cell_weights is not None:
            summary[f"{metric}_weighted"] = float(np.dot(cell_weights, table[metric]))
    return summary


def nuisance_performance_comparison_table(
    summaries: dict[str, dict[str, float]],
    *,
    caption: str,
    label: str,
    notes: str = "",
    r2_only: bool = False,
) -> str:
    """LaTeX table of the cross-fitted performance of several learners.

    ``summaries`` maps a learner label (e.g. ``"CatBoost"``) to its
    :func:`summarize_nuisance_performance` output, one row per learner. The
    columns are the mean outcome R2 on ``D`` and ``X`` and the McFadden and
    McKelvey--Zavoina R2 of the propensity, with the normalized losses in
    addition if ``r2_only=False``. Missing keys render as ``--``.
    """
    r2_keys = ("r2_dy_dx_mean", "ml_m_pseudo_r2", "ml_m_mz_r2")
    r2_heads = ("Outcome $R^2$", "McFadden pseudo-$R^2$", "McKelvey--Zavoina $R^2$")
    if r2_only:
        keys, heads = r2_keys, r2_heads
    else:
        keys = ("ml_g_norm_rmse", "ml_m_norm_logloss", *r2_keys)
        heads = ("Norm. RMSE", "Norm. log-loss", *r2_heads)
    rows = [
        " & ".join([name, *(_fmt(vals, key) for key in keys)]) + r" \\"
        for name, vals in summaries.items()
    ]
    header = " & ".join(["Learner", *heads]) + r" \\"
    return _table(caption, label, "l" + "c" * len(keys), [header], rows, notes)


def outcome_difference_r2_eventtime_table(
    frames: dict[str, pd.DataFrame],
    *,
    caption: str,
    label: str,
    notes: str = "",
    aggregations: tuple[str, ...] = ("weighted", "pooled", "mean"),
) -> str:
    """LaTeX table of the outcome-difference R2s by event time, one panel per scheme.

    ``frames`` maps a model label to its :func:`outcome_difference_r2_by_aggregate`
    output for the event study. Rows are event times; columns are the
    learner-free ``R^2_{Delta Y ~ D}`` (read from the first frame) and, per
    model, ``R^2_{Delta Y ~ D,X}`` and the partial ``R^2_{Delta Y ~ X | D}``.
    Panels: weighted by the event-study weights, pooled over cells, and the
    simple mean over cells (all three by default, a subset via
    ``aggregations``). With a single aggregation the panel heading is omitted.
    """
    first = next(iter(frames.values()))
    event_times = list(first["aggregation"])
    n_cols = 2 + 2 * len(frames)
    by_model = {name: df.set_index("aggregation") for name, df in frames.items()}
    texts = {
        "weighted": "weighted by the event-study weights",
        "pooled": "pooled over cells",
        "mean": "mean over cells",
    }
    panels = [(a, "ABC"[i], texts[a]) for i, a in enumerate(aggregations)]
    rows = []
    for scheme, letter, text in panels:
        if letter != "A":
            rows.append(r"\midrule")
        if len(panels) > 1:
            rows.append(rf"\multicolumn{{{n_cols}}}{{l}}{{Panel {letter}: {text}}} \\")
        for e in event_times:
            ref = by_model[next(iter(by_model))].loc[e]
            cells = [f"${e}$", _num(ref[f"r2_dy_d_{scheme}"])]
            for df in by_model.values():
                cells += [
                    _num(df.loc[e, f"r2_dy_dx_{scheme}"]),
                    _num(df.loc[e, f"partial_r2_dy_x_d_{scheme}"]),
                ]
            rows.append(" & ".join(cells) + r" \\")
    model_head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{name}}}" for name in frames)
    rules = " ".join(
        rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(frames))
    )
    header = [
        rf" & & {model_head} \\",
        rules,
        r"Event time & $R^2_{\Delta Y \sim D}$ & "
        + " & ".join(
            [r"$R^2_{\Delta Y \sim D, X}$ & $R^2_{\Delta Y \sim X \mid D}$"]
            * len(frames)
        )
        + r" \\",
    ]
    return _table(caption, label, "l" + "c" * (n_cols - 1), header, rows, notes)


def _num(value: float, decimals: int = 3) -> str:
    """Rounded number for a LaTeX cell, with a math-mode minus and no ``-0``."""
    text = f"{value:.{decimals}f}"
    if not text.startswith("-"):
        return text
    return f"${text}$" if float(text) != 0.0 else text[1:]


def _fmt(vals: dict[str, float], key: str) -> str:
    value = vals.get(key)
    return _num(value) if value is not None else "--"


def _table(
    caption: str,
    label: str,
    colspec: str,
    header: list[str],
    rows: list[str],
    notes: str,
) -> str:
    parts = [
        r"\begin{table}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\small",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        *header,
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
    ]
    if notes:
        parts += [r"\begin{tablenotes}", notes, r"\end{tablenotes}"]
    parts.append(r"\end{table}")
    return "\n".join(parts) + "\n"
