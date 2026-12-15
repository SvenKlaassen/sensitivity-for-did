"""LaTeX coverage tables from the coverage-sweep result CSVs.

Simulation-only: builds complete ``table`` environments (booktabs, ready to
``\\input``) from the long-format coverage frames, one table per
``(nuisance, sensitivity_input)`` slice -- the caller filters and supplies
caption/label/notes. Layout mirrors the oracle-parameter table: one block per
unit (cell or aggregation unit) with the shared key printed on the first row and one
row per estimand. :func:`coverage_summary_table` condenses several sweeps into one
table of the binding endpoint per design and learner.
"""

from __future__ import annotations

import pandas as pd

__all__ = [
    "aggregated_coverage_table",
    "cellwise_coverage_table",
    "coverage_summary",
    "coverage_summary_table",
]

# Fixed estimand row order within each block.
_ESTIMAND_ORDER = ["ATE", "ATT", "ATU"]

# Metric columns shared by both tables: one-sided coverages, then lengths, then
# the signed midpoint bias.
_METRICS = [
    ("sensitivity_lower_coverage", "{:.3f}"),
    ("sensitivity_upper_coverage", "{:.3f}"),
    ("standard_lower_coverage", "{:.3f}"),
    ("standard_upper_coverage", "{:.3f}"),
    ("sensitivity_lower_length", "{:.3f}"),
    ("sensitivity_upper_length", "{:.3f}"),
    ("standard_ci_half_length", "{:.3f}"),
    ("theta_s_bias", "{:.3f}"),
]


def _two_row_header(key_heads: list[str]) -> list[str]:
    """Grouped header: coverage / length spans over lower/upper columns."""
    n_key = len(key_heads) + 1  # + Estimand
    group = (
        [""] * n_key
        + [r"\multicolumn{2}{c}{Sens. coverage}", r"\multicolumn{2}{c}{Std. coverage}"]
        + [r"\multicolumn{2}{c}{Sens. length}", "Std.", ""]
    )
    heads = key_heads + ["Estimand"] + ["lower", "upper"] * 3 + ["length", "bias"]
    first = n_key + 1
    cmid = " ".join(
        rf"\cmidrule(lr){{{a}-{a + 1}}}" for a in range(first, first + 6, 2)
    )
    return [" & ".join(group) + r" \\", cmid, " & ".join(heads) + r" \\"]


def _sort_blocks(df: pd.DataFrame, key_cols: list[str]) -> pd.DataFrame:
    """Sort by the block keys, then estimand in the fixed ATE/ATT/ATU order."""
    df = df.assign(_estimand_rank=df["estimand"].map(_ESTIMAND_ORDER.index).astype(int))
    return df.sort_values([*key_cols, "_estimand_rank"])


def _blocks(df: pd.DataFrame, key_cols: list[str], key_fmts: list[str]) -> list[str]:
    """TeX rows: shared keys on each block's first row, one row per estimand."""
    lines: list[str] = []
    keys = df[key_cols].drop_duplicates().to_numpy()
    for i, key in enumerate(keys):
        if i > 0:
            lines.append(r"\midrule")
        sub = df[(df[key_cols] == key).all(axis=1)]
        shared = [fmt.format(v) for fmt, v in zip(key_fmts, key, strict=True)]
        for j, (_, row) in enumerate(sub.iterrows()):
            fields = (shared if j == 0 else [""] * len(shared)) + [row["estimand"]]
            fields += [fmt.format(row[col]) for col, fmt in _METRICS]
            lines.append(" & ".join(fields) + r" \\")
    return lines


def _table(
    df: pd.DataFrame,
    key_cols: list[str],
    key_heads: list[str],
    key_fmts: list[str],
    *,
    caption: str,
    label: str,
    notes: str = "",
) -> str:
    colspec = "l" + "c" * (len(key_heads) + len(_METRICS))
    parts = [
        r"\begin{table}[!t]",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{0.9}",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        *_two_row_header(key_heads),
        r"\midrule",
        *_blocks(df, key_cols, key_fmts),
        r"\bottomrule",
        r"\end{tabular}",
    ]
    if notes:
        parts += [r"\begin{tablenotes}", notes, r"\end{tablenotes}"]
    parts.append(r"\end{table}")
    return "\n".join(parts) + "\n"


def cellwise_coverage_table(
    df: pd.DataFrame, *, caption: str, label: str, notes: str = ""
) -> str:
    """Per-cell coverage table for one ``(nuisance, sensitivity_input)`` slice.

    ``df`` is the pre-filtered cellwise coverage frame; blocks are cells
    ``(g, t_0, t_1)`` in canonical order with one row per estimand, columns the
    one-sided coverages and split interval lengths. The three cell keys share a
    single tuple column to keep the table inside the text block.
    """
    df = _sort_blocks(df, ["g", "t_pre", "t_eval"])
    df = df.assign(
        _cell=[
            f"({g:.0f}, {t0:.0f}, {t1:.0f})"
            for g, t0, t1 in zip(df["g"], df["t_pre"], df["t_eval"], strict=True)
        ]
    )
    return _table(
        df,
        ["_cell"],
        [r"$(g, t_0, t_1)$"],
        ["{}"],
        caption=caption,
        label=label,
        notes=notes,
    )


#: Block header of the aggregated table per aggregation scheme.
_SCHEME_HEADS = {
    "eventstudy": r"Event $e$",
    "group": r"Group $g$",
    "time": r"Period $t$",
}


def aggregated_coverage_table(
    df: pd.DataFrame,
    *,
    caption: str,
    label: str,
    notes: str = "",
    scheme: str = "eventstudy",
) -> str:
    """Aggregated variant of :func:`cellwise_coverage_table` for one scheme.

    Blocks are the aggregation units of ``scheme`` (the ``aggregation`` column of
    the aggregated coverage frame): event times, cohorts or calendar periods.
    """
    df = _sort_blocks(df, ["aggregation"])
    return _table(
        df,
        ["aggregation"],
        [_SCHEME_HEADS[scheme]],
        ["{:.0f}"],
        caption=caption,
        label=label,
        notes=notes,
    )


# --- Cross-design summary of the binding endpoint ----------------------------

#: Design rows in table order: (assignment_method, control_group) -> label.
_DESIGNS = {
    (
        "simultaneous",
        "never_treated",
    ): "Simultaneous assignment, never-treated controls",
    ("simultaneous", "not_yet_treated"): (
        "Simultaneous assignment, not-yet-treated controls"
    ),
    ("sequential", "never_treated"): "Sequential assignment, never-treated controls",
    ("sequential", "not_yet_treated"): (
        "Sequential assignment, not-yet-treated controls"
    ),
}
_LEARNERS = {"linear": "Linear", "nonlinear": "Boosted"}
_PANELS = {
    "from_mu2": r"$R^2_{\alpha\sim\alpha_s,k}$ estimated at $\mu_k^2$",
    "from_r_mu2": r"$R^2_{\alpha\sim\alpha_s,k}$ at its oracle value",
}
_SUMMARY_KEYS = ["r2_alpha_source", "assignment_method", "control_group", "nuisance"]

#: Share of repetitions on the sign-free standard error from which an aggregate
#: is near cancellation: its truth is not pinned to one endpoint.
_NEAR_CANCELLATION = 0.5


def _binding(df: pd.DataFrame, level: float) -> pd.DataFrame:
    """Binding-endpoint coverage and se/sd ratios per unit.

    The true effect lies on the lower endpoint if the short estimate overshoots
    it (``theta_s_bias > 0``) and on the upper one otherwise. ``se_sd`` is the
    mean over repetitions of the estimated standard error of that endpoint
    estimate over its Monte Carlo standard deviation. The coverage frames do not
    store the endpoint standard error, but its mean is recovered exactly: the
    interval endpoint is ``theta_lower - z * se_lower`` and the short estimate is
    the midpoint of the two bounds, so ``sensitivity_lower_length`` (the mean of
    ``theta_s - lower``) equals ``sens_half_width + z * mean(se_lower)``.
    ``std_se_sd`` is the same ratio for the short estimate itself: the standard
    interval is ``theta_s -+ z * se``, so ``standard_ci_half_length`` is
    ``z * mean(se)``.
    """
    from scipy.stats import norm

    z = norm.ppf(level)
    low = df["theta_s_bias"] > 0
    pick = lambda a, b: df[a].where(low, df[b])  # noqa: E731
    length = pick("sensitivity_lower_length", "sensitivity_upper_length")
    se = (length - df["sens_half_width"]) / z
    return df.assign(
        cov=pick("sensitivity_lower_coverage", "sensitivity_upper_coverage"),
        std_cov=pick("standard_lower_coverage", "standard_upper_coverage"),
        se_sd=se / pick("sensitivity_lb_std", "sensitivity_ub_std"),
        std_se_sd=df["standard_ci_half_length"] / z / df["theta_s_std"],
    )


def coverage_summary(
    cw: pd.DataFrame, ag: pd.DataFrame, *, level: float
) -> pd.DataFrame:
    """Binding-endpoint coverage per route, design and learner.

    ``cw`` and ``ag`` are the pooled cellwise and aggregated coverage frames of
    several sweeps (one ``n_obs``). Cells pool the estimands. Aggregates near
    cancellation (``sign_free_share >= 0.5``) are left out of the aggregate
    statistics, because the true effect is not on one endpoint there; their
    number is kept as ``{scheme}_n_sign_free``. The se/sd columns
    are medians over the units, because a few small cells have heavy-tailed
    endpoint standard errors that would dominate a mean.
    """
    cells = _binding(cw, level)
    out = cells.groupby(_SUMMARY_KEYS).agg(
        cell_std=("std_cov", "mean"),
        cell_std_se_sd=("std_se_sd", "median"),
        cell_mean=("cov", "mean"),
        cell_min=("cov", "min"),
        cell_se_sd=("se_sd", "median"),
    )
    near = ag["sign_free_share"].fillna(0.0) >= _NEAR_CANCELLATION
    aggs = _binding(ag[~near], level)
    sign_free = ag[near]
    for scheme in ("eventstudy", "group"):
        part = aggs[aggs["scheme"] == scheme].groupby(_SUMMARY_KEYS)
        out[f"{scheme}_mean"] = part["cov"].mean()
        out[f"{scheme}_min"] = part["cov"].min()
        out[f"{scheme}_se_sd"] = part["se_sd"].median()
        sf = sign_free[sign_free["scheme"] == scheme].groupby(_SUMMARY_KEYS)
        out[f"{scheme}_n_sign_free"] = sf.size().reindex(out.index, fill_value=0)
    return out.reset_index()


def coverage_summary_table(
    summary: pd.DataFrame, *, caption: str, label: str, notes: str = ""
) -> str:
    """LaTeX table of :func:`coverage_summary`: one panel per route.

    Each design is a sub-heading with one row per learner. The first block is
    the unadjusted (standard) interval in the cells (mean coverage, se/sd of the
    short estimate); the blocks under "Sensitivity confidence interval" are the
    cells and the event-study and group aggregates (mean, minimum, endpoint
    se/sd).
    """
    blocks = [
        ("Unadjusted", ["std", "std_se_sd"], "cell"),
        ("Cells", ["mean", "min", "se_sd"], "cell"),
        ("Event-study", ["mean", "min", "se_sd"], "eventstudy"),
        ("Group", ["mean", "min", "se_sd"], "group"),
    ]
    heads = {
        "mean": "Mean",
        "min": "Min.",
        "se_sd": "se/sd",
        "std": "Mean",
        "std_se_sd": "se/sd",
    }
    n_cols = 1 + sum(len(cols) for _, cols, _ in blocks)
    n_std = len(blocks[0][1])
    n_sens = n_cols - 1 - n_std
    top = [
        "",
        rf"\multicolumn{{{n_std}}}{{c}}{{}}",
        rf"\multicolumn{{{n_sens}}}{{c}}{{Sensitivity confidence interval}}",
    ]
    group, cmid, first = [""], [], 2
    for title, cols, _ in blocks:
        group.append(rf"\multicolumn{{{len(cols)}}}{{c}}{{{title}}}")
        cmid.append(rf"\cmidrule(lr){{{first}-{first + len(cols) - 1}}}")
        first += len(cols)
    sub = ["Learner"] + [heads[c] for _, cols, _ in blocks for c in cols]
    lines = [
        " & ".join(top) + r" \\",
        rf"\cmidrule(lr){{{2 + n_std}-{n_cols}}}",
        " & ".join(group) + r" \\",
        " ".join(cmid),
        " & ".join(sub) + r" \\",
    ]

    index = summary.set_index(_SUMMARY_KEYS)
    for i, (source, panel) in enumerate(
        (s, p) for s, p in _PANELS.items() if s in set(summary["r2_alpha_source"])
    ):
        lines.append(r"\midrule")
        letter = "AB"[i]
        lines.append(rf"\multicolumn{{{n_cols}}}{{l}}{{Panel {letter}: {panel}}} \\")
        lines.append(r"\midrule")
        for design, design_label in _DESIGNS.items():
            keys = [(source, *design, nuisance) for nuisance in _LEARNERS]
            if not any(key in index.index for key in keys):
                continue
            lines.append(rf"\multicolumn{{{n_cols}}}{{l}}{{{design_label}}} \\")
            for key, learner in zip(keys, _LEARNERS.values(), strict=True):
                if key not in index.index:
                    continue
                row = index.loc[key]
                fields = [rf"\quad {learner}"]
                fields += [
                    f"{row[f'{prefix}_{c}']:.3f}"
                    for _, cols, prefix in blocks
                    for c in cols
                ]
                lines.append(" & ".join(fields) + r" \\")
    parts = [
        r"\begin{table}[!t]",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{0.9}",
        rf"\begin{{tabular}}{{l{'c' * (n_cols - 1)}}}",
        r"\toprule",
        *lines,
        r"\bottomrule",
        r"\end{tabular}",
    ]
    if notes:
        parts += [r"\begin{tablenotes}", notes, r"\end{tablenotes}"]
    parts.append(r"\end{table}")
    return "\n".join(parts) + "\n"
