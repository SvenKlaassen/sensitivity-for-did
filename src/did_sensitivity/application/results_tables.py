"""LaTeX summary tables for cellwise / event-study DiD estimates and robustness values.

Two-step API, ``*_estimates_frame`` reshapes one already-computed
``(bounds, rv)``/``(agg, rv_agg)`` pair (one nuisance model) into a tidy row
set; the caller ``pd.concat``s tidy frames across models and
``*_estimates_table`` turns the combined frame into a ready-to-``\\input``
LaTeX ``table`` environment, one block per cell (or event time) with one row
per model. The layout is compact, so that the 16 cells of the extended HRS
sample fit on one page.
"""

from __future__ import annotations

import pandas as pd
from scipy.stats import norm

from .nuisance_performance import _num

__all__ = [
    "cellwise_estimates_frame",
    "cellwise_estimates_table",
    "eventstudy_estimates_frame",
    "eventstudy_estimates_table",
]

_METRIC_HEADS = ["ATT", "SE", r"$RV_\mu$", r"$RVa_\mu$"]
_EQUIV_HEAD = r"Equiv.\ strength of $X$"


def cellwise_estimates_frame(
    bounds: pd.DataFrame,
    rv: pd.DataFrame,
    *,
    model: str,
    estimand: str = "att",
) -> pd.DataFrame:
    """Tidy ``(g, t_pre, t_eval, model, theta, se, rv_mu, rva_mu)`` frame.

    ``bounds`` is a cellwise fit's ``.bounds`` (``fit_cellwise_from_fit``); ``rv`` is
    ``did_sensitivity.sensitivity.robustness_values``'s output for the same
    cells. Both keyed by ``(g, t_pre, t_eval)``; ``model`` tags the output rows
    (e.g. ``"CatBoost"``) for :func:`cellwise_estimates_table` to group on.
    """
    theta_col, se_col = f"{estimand}_theta", f"{estimand}_se"
    out = bounds[["g", "t_pre", "t_eval", theta_col, se_col]].rename(
        columns={theta_col: "theta", se_col: "se"}
    )
    out = out.merge(
        rv[["g", "t_pre", "t_eval", "rv_mu", "rva_mu"]], on=["g", "t_pre", "t_eval"]
    )
    out.insert(3, "model", model)
    return out


def eventstudy_estimates_frame(
    agg: pd.DataFrame,
    rv_agg: pd.DataFrame,
    *,
    model: str,
    level: float,
    estimand: str = "att",
) -> pd.DataFrame:
    """Tidy ``(aggregation, model, theta, se, rv_mu, rva_mu)`` frame.

    ``agg`` is a ``CellwiseResult.aggregate(...)`` result (or
    ``aggregated_bounds``'s output); ``rv_agg`` is
    ``did_sensitivity.sensitivity.aggregated_robustness_values``'s output for
    the same aggregation units. Unlike the cellwise frame, the aggregated
    frame carries no ``se`` column directly -- ``se`` is recovered from the
    standard (non-sensitivity) CI half-width it was built from, using the same
    one-sided ``z = norm.ppf(level)`` convention as the rest of the
    sensitivity pipeline.
    """
    z = norm.ppf(level)
    theta_col = f"{estimand}_theta"
    lo_col, hi_col = f"{estimand}_std_ci_lower", f"{estimand}_std_ci_upper"
    out = agg[["aggregation", theta_col]].rename(columns={theta_col: "theta"})
    # doubleml's own aggregation_names (the source of this column) are strings
    # even for numeric event times -- cast so it matches the cellwise frame's
    # numeric g/t_pre/t_eval and survives a CSV round-trip without surprises.
    out["aggregation"] = out["aggregation"].astype(float)
    out["se"] = (agg[hi_col] - agg[lo_col]) / (2.0 * z)
    out.insert(2, "model", model)
    rv_small = rv_agg[["aggregation", "rv_mu_agg", "rva_mu_agg"]].rename(
        columns={"rv_mu_agg": "rv_mu", "rva_mu_agg": "rva_mu"}
    )
    rv_small = rv_small.assign(aggregation=rv_small["aggregation"].astype(float))
    out = out.merge(rv_small, on="aggregation")
    return out


def _block_label(values: list[str]) -> str:
    """``$(8, 7, 8)$`` for a cell, ``$-2$`` for an event time."""
    return f"${values[0]}$" if len(values) == 1 else f"$({', '.join(values)})$"


def _estimates_table(
    df: pd.DataFrame,
    key_cols: list[str],
    *,
    caption: str,
    label: str,
    notes: str = "",
    decimals: int = 0,
    implied: pd.DataFrame | None = None,
) -> str:
    if implied is not None:
        merge_cols = [*key_cols, "model"]
        df = df.merge(
            implied[[*merge_cols, "implied_value"]],
            on=merge_cols,
            how="left",
            validate="one_to_one",
        )
    heads = _METRIC_HEADS if implied is None else [*_METRIC_HEADS, _EQUIV_HEAD]
    models = list(dict.fromkeys(df["model"]))
    symbols = {"g": "g", "t_pre": "t_0", "t_eval": "t_1", "aggregation": "e"}
    key_head = _block_label([symbols[c] for c in key_cols])
    header = " & ".join([key_head, "Learner", *heads]) + r" \\"

    body: list[str] = []
    keys = df[key_cols].drop_duplicates().to_numpy()
    for i, key in enumerate(keys):
        if i > 0:
            body.append(r"\addlinespace[1.5pt]")
        block = df[(df[key_cols] == key).all(axis=1)]
        for j, model in enumerate(models):
            row = [_block_label([f"{v:.0f}" for v in key]) if j == 0 else "", model]
            match = block[block["model"] == model]
            if match.empty:
                row += ["--"] * len(heads)
            else:
                r = match.iloc[0]
                row += [
                    _num(r["theta"], decimals),
                    f"{r['se']:.{decimals}f}",
                    f"{r['rv_mu']:.3f}",
                    f"{r['rva_mu']:.3f}",
                ]
                if implied is not None:
                    value = r["implied_value"]
                    row.append("--" if pd.isna(value) else f"{value:.3f}")
            body.append(" & ".join(row) + r" \\")

    parts = [
        r"\begin{table}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\footnotesize\renewcommand{\arraystretch}{0.9}",
        rf"\begin{{tabular}}{{ll{'c' * len(heads)}}}",
        r"\toprule",
        header,
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
    ]
    if notes:
        parts += [r"\begin{tablenotes}", notes, r"\end{tablenotes}"]
    parts.append(r"\end{table}")
    return "\n".join(parts) + "\n"


def cellwise_estimates_table(
    df: pd.DataFrame,
    *,
    caption: str,
    label: str,
    notes: str = "",
    decimals: int = 0,
    implied: pd.DataFrame | None = None,
) -> str:
    """LaTeX table of cellwise ATT estimates, SEs and robustness values.

    ``df`` is the concatenation of :func:`cellwise_estimates_frame` calls
    across nuisance models. One block per cell ``(g, t_0, t_1)``, one row per
    ``model`` within the block, columns ``ATT``, ``SE``, ``RV_mu`` and
    ``RVa_mu``. ``decimals`` controls the ATT/SE
    display precision (default ``0``, matching a currency-scale outcome like
    Dobkin's `oop_spend`; pass e.g. ``3`` for a log-scale outcome). ``implied``
    (the key columns, ``model`` and ``implied_value``) adds the equivalent confounding
    strength of the covariates as a last column, with a dash for models without an
    entry.
    """
    return _estimates_table(
        df,
        ["g", "t_pre", "t_eval"],
        caption=caption,
        label=label,
        notes=notes,
        decimals=decimals,
        implied=implied,
    )


def eventstudy_estimates_table(
    df: pd.DataFrame,
    *,
    caption: str,
    label: str,
    notes: str = "",
    decimals: int = 0,
    implied: pd.DataFrame | None = None,
) -> str:
    """Event-study variant of :func:`cellwise_estimates_table`.

    ``df`` is the concatenation of :func:`eventstudy_estimates_frame` calls;
    blocks are event times (the ``aggregation`` column). See
    :func:`cellwise_estimates_table` for ``decimals`` and ``implied``.
    """
    return _estimates_table(
        df,
        ["aggregation"],
        caption=caption,
        label=label,
        notes=notes,
        decimals=decimals,
        implied=implied,
    )
