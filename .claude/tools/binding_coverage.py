"""Binding-side evaluation of the coverage sweeps (agent helper).

NOT part of the replication package: this is a diagnostic Claude runs against the
working tree, deliberately kept out of `src/` and `scripts/` so the AEA artifact
stays limited to what reproduces the paper. Self-contained -- pandas/numpy/yaml
only, no `did_sensitivity` import.

Under the `oracle` calibration arm the bias identity holds with equality, so the
true effect lies *on* one endpoint of the identified set. Only that endpoint is
**binding** -- it targets the nominal level with zero slack -- while the opposite
endpoint is conservative by construction. Averaging the two one-sided coverages,
or reading the conservative one, therefore says nothing. This helper selects the
binding side per cell and reports its level, spread, minima and design-axis
breakdowns.

Binding side: `theta_s_bias > 0` (short estimate overshoots, truth below) makes
the **lower** endpoint binding; `theta_s_bias < 0` the **upper** one. Cross-checked
against the independent "tight endpoint" rule in `sanity_checks`.

`assignment_method` and `control_group` vary only *across* sweep directories, so
directories are pooled. Scenario columns exist only for keys a config swept in its
`grid` block, so base-level values are backfilled from each `metadata.yml`.

`--aggregated` reads `aggregated_coverage.csv` instead, with units `scheme` x
`aggregation`. Where the cellwise biases of an aggregate nearly cancel, its
endpoint CIs use the sign-free variance in most repetitions
(`sign_free_share >= 0.5`). The truth is then not pinned to one endpoint, so the
binding-side premise does not hold; those rows are listed separately and left
out of the sanity checks.

Protocol and interpretation: .claude/coverage-evaluation.md

Usage:
    uv run python .claude/tools/binding_coverage.py
    uv run python .claude/tools/binding_coverage.py --dgp 1
    uv run python .claude/tools/binding_coverage.py --results results/sweep_dgp1
    uv run python .claude/tools/binding_coverage.py --check
    uv run python .claude/tools/binding_coverage.py --aggregated --dgp 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# Scenario columns, with the `run_simulation` default used when a config left the
# key out of its `grid` block (and so out of the written CSV).
SCENARIO_DEFAULTS = {
    "dgp_type": None,  # always present in base
    "assignment_method": "simultaneous",
    "control_group": "never_treated",
    "nuisance": "linear",
    "n_obs": None,  # always present in base
    "sensitivity_input": "oracle",
    "r2_alpha_source": "from_mu2",
}

# Report blocks. dgp_type and n_obs dominate the variation, so every table is
# computed within a rung rather than pooled across rungs.
BLOCK_KEYS = ("dgp_type", "n_obs")

# Design axes the binding side is broken down by. `calibration` is the
# sensitivity-input pair (arm x treatment-side route), built by add_binding_side.
SPLIT_AXES = ("assignment_method", "control_group", "nuisance", "calibration")

# Unit coordinates scanned for patterns within a block: cells, and aggregates.
CELL_AXES = ("event_time", "g", "phase", "estimand")
AGG_AXES = ("scheme", "aggregation", "estimand")

# Share of repetitions on the sign-free variance from which an aggregate counts as
# near cancellation.
NEAR_CANCELLATION = 0.5

# Two-sided normal quantile for the Monte-Carlo band on a coverage estimate.
Z_MC = 1.96


def load_coverage(dirs, filename: str = "cellwise_coverage.csv") -> pd.DataFrame:
    """Pool one coverage CSV (`filename`) of several sweep directories.

    Each directory's `metadata.yml` supplies the scenario values the CSV omits
    plus the nominal `level`. A `sweep` column keeps rows traceable to their run.
    An aggregated frame written before the sweep had several schemes gets
    `scheme = "eventstudy"`.
    """
    frames = []
    for directory in dirs:
        path = Path(directory)
        csv_path, meta_path = path / filename, path / "metadata.yml"
        if not csv_path.exists():
            raise FileNotFoundError(f"no {filename} under {str(path)!r}.")
        if not meta_path.exists():
            raise FileNotFoundError(
                f"no metadata.yml under {str(path)!r}; the scenario columns a config "
                "fixed in its `base` block cannot be recovered without it."
            )
        base = yaml.safe_load(meta_path.read_text(encoding="utf-8"))["config"]["base"]
        frame = pd.read_csv(csv_path)
        for axis, default in SCENARIO_DEFAULTS.items():
            if axis not in frame.columns:
                value = base.get(axis, default)
                if value is None:
                    raise ValueError(
                        f"{str(csv_path)!r} has no {axis!r} column and "
                        f"{str(meta_path)!r} does not record it either."
                    )
                frame[axis] = value
        if "aggregation" in frame.columns and "scheme" not in frame.columns:
            frame["scheme"] = "eventstudy"
        frame.insert(0, "sweep", path.name)
        frame["level"] = float(base.get("level", 0.90))
        frames.append(frame)
    if not frames:
        raise ValueError("no sweep directories given.")
    return pd.concat(frames, ignore_index=True)


def add_binding_side(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the binding-side columns to a pooled coverage frame.

    Adds `binding_side` and the matching `binding_coverage`,
    `conservative_coverage`, `binding_standard_coverage`, `binding_length`;
    `binding_ambiguous` (the bias is within MC noise of zero, so the side is not
    resolved); `below_threshold`/`at_nominal` against the MC band;
    `near_cancellation` (aggregates mostly on the sign-free variance); and the
    coordinates `calibration` and, for cells, `event_time`, `phase`.
    """
    out = df.copy()
    lower_binds = out["theta_s_bias"] > 0
    out["binding_side"] = np.where(lower_binds, "lower", "upper")
    pairs = (
        ("binding_coverage", "sensitivity_lower", "sensitivity_upper", "_coverage"),
        (
            "conservative_coverage",
            "sensitivity_upper",
            "sensitivity_lower",
            "_coverage",
        ),
        ("binding_standard_coverage", "standard_lower", "standard_upper", "_coverage"),
        ("binding_length", "sensitivity_lower", "sensitivity_upper", "_length"),
    )
    for name, if_lower, if_upper, suffix in pairs:
        out[name] = np.where(
            lower_binds, out[if_lower + suffix], out[if_upper + suffix]
        )

    n_rep = out["n_rep"].to_numpy(dtype=float)
    out["binding_ambiguous"] = out["theta_s_bias"].abs() < (
        2.0 * out["theta_s_std"] / np.sqrt(n_rep)
    )
    level = out["level"].to_numpy(dtype=float)
    mc_se = np.sqrt(level * (1.0 - level) / n_rep)
    out["below_threshold"] = out["binding_coverage"] < level - Z_MC * mc_se
    out["at_nominal"] = out["binding_coverage"] >= level

    sign_free = out.get("sign_free_share", pd.Series(0.0, index=out.index))
    out["near_cancellation"] = sign_free.fillna(0.0) >= NEAR_CANCELLATION

    out["calibration"] = out["sensitivity_input"] + "/" + out["r2_alpha_source"]
    if "g" in out.columns:
        out["event_time"] = out["t_eval"] - out["g"]
        out["phase"] = np.where(out["t_eval"] >= out["g"], "post", "pre")
    return out


def binding_summary(df: pd.DataFrame, by=None) -> pd.DataFrame:
    """Level, spread and failure share of the binding coverage.

    `by` is a column name or sequence; None summarises the frame as a whole.
    `std_mean` is the standard interval on the *same* (binding) side -- the
    value-added baseline -- and `ratio_median` the median |bias| / half-width,
    which is ~1 when the oracle bias identity holds and >> 1 where the truth is
    outside the band altogether.
    """
    stats = {
        "n_cells": ("binding_coverage", "size"),
        "mean": ("binding_coverage", "mean"),
        "sd": ("binding_coverage", "std"),
        "min": ("binding_coverage", "min"),
        "q05": ("binding_coverage", lambda s: s.quantile(0.05)),
        "q10": ("binding_coverage", lambda s: s.quantile(0.10)),
        "median": ("binding_coverage", "median"),
        "q90": ("binding_coverage", lambda s: s.quantile(0.90)),
        "frac_below": ("below_threshold", "mean"),
        "frac_at_nominal": ("at_nominal", "mean"),
        "std_mean": ("binding_standard_coverage", "mean"),
        "ratio_median": ("bias_over_half_width", "median"),
    }
    if by is None:
        # One constant group, so the whole-frame row goes through the same
        # aggregation as every split -- no second code path to keep in step.
        whole = df.assign(_all="all").groupby("_all", dropna=False).agg(**stats)
        return whole.reset_index(drop=True)
    by = [by] if isinstance(by, str) else list(by)
    return df.groupby(by, dropna=False).agg(**stats).reset_index()


def stacked_summary(df: pd.DataFrame, *, axes=SPLIT_AXES + CELL_AXES) -> pd.DataFrame:
    """One long table of every one-way summary, per block.

    Columns: the block keys, then `axis`/`value` naming the split (the whole block
    is `axis="overall"`), then the `binding_summary` statistics.
    """
    keys = list(BLOCK_KEYS)
    rows = []
    for block, sub in df.groupby(keys, dropna=False, sort=True):
        block_values = dict(zip(keys, block, strict=True))
        rows.append(
            binding_summary(sub).assign(axis="overall", value="all", **block_values)
        )
        for axis in axes:
            part = binding_summary(sub, axis).rename(columns={axis: "value"})
            part["value"] = part["value"].astype(str)
            rows.append(part.assign(axis=axis, **block_values))
    stacked = pd.concat(rows, ignore_index=True)
    lead = keys + ["axis", "value"]
    return stacked[lead + [c for c in stacked.columns if c not in lead]]


# Identification + diagnostics printed for the weakest cells.
WORST_COLS = [
    "sweep",
    "nuisance",
    "calibration",
    "estimand",
    "g",
    "t_pre",
    "t_eval",
    "binding_side",
    "binding_coverage",
    "binding_standard_coverage",
    "theta_s_bias",
    "sens_half_width",
    "bias_over_half_width",
    "binding_ambiguous",
]

# The same for aggregates, with the share of repetitions on the sign-free variance.
AGG_WORST_COLS = [
    *WORST_COLS[:4],
    "scheme",
    "aggregation",
    *WORST_COLS[7:],
    "sign_free_share",
]


def worst_cells(df: pd.DataFrame, k: int = 10, cols=WORST_COLS) -> pd.DataFrame:
    """The `k` units with the lowest binding coverage, with their diagnostics.

    `bias_over_half_width` separates the two failure modes: near 1 the band is on
    target and the cell is losing on Monte-Carlo dispersion of a zero-slack
    endpoint; >> 1 the truth is outside the band -- bias the band was never meant
    to cover, e.g. a misspecified linear nuisance.
    """
    return df.nsmallest(k, "binding_coverage")[cols].reset_index(drop=True)


def pattern_scan(df: pd.DataFrame, *, axes=CELL_AXES) -> dict[str, pd.DataFrame]:
    """One-way binding summaries over the cell coordinates, keyed by axis."""
    return {axis: binding_summary(df, axis) for axis in axes}


def sanity_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Premise checks for the binding-side reading, as check/value/ok rows.

    `rule_concordance` compares the bias-sign rule against the tight-endpoint rule
    and must stay at 1.0: they identify the same endpoint by different routes, so
    a departure means the bias identity no longer pins the truth to an endpoint
    and the binding/conservative split needs re-deriving. `conservative_min`
    guards the other half of the premise. Near-cancellation aggregates are left
    out of the premise checks (counted in `near_cancellation_rows`); the row
    count per scenario uses every row.
    """
    core = df[~df["near_cancellation"]]
    tight_side = np.where(
        core["sensitivity_lb_bias"].abs() < core["sensitivity_ub_bias"].abs(),
        "lower",
        "upper",
    )
    concordance = float((core["binding_side"].to_numpy() == tight_side).mean())
    binding_is_min = float(
        (core["binding_coverage"] <= core["conservative_coverage"]).mean()
    )
    conservative_min = float(core["conservative_coverage"].min())
    ambiguous_share = float(core["binding_ambiguous"].mean())
    near_rows = int(df["near_cancellation"].sum())
    counts = df.groupby(
        ["sweep", *SPLIT_AXES, *BLOCK_KEYS, "estimand"], dropna=False
    ).size()
    level_min = float(df["level"].min())
    checks = [
        ("rule_concordance", concordance, concordance == 1.0),
        ("binding_is_lower_coverage", binding_is_min, binding_is_min >= 0.95),
        ("conservative_min", conservative_min, conservative_min >= level_min),
        ("ambiguous_share", ambiguous_share, ambiguous_share < 0.05),
        ("cells_per_scenario", float(counts.min()), counts.nunique() == 1),
        ("near_cancellation_rows", float(near_rows), True),
    ]
    return pd.DataFrame(checks, columns=["check", "value", "ok"])


def _fmt(frame: pd.DataFrame) -> str:
    """A summary frame as a fixed-width block (no tabulate dependency)."""
    return frame.to_string(index=False, float_format=lambda v: f"{v:.3f}")


def binding_report(df: pd.DataFrame, *, worst_k: int = 10, aggregated=False) -> str:
    """The full markdown report: one block per (dgp_type, n_obs) rung."""
    level = float(df["level"].iloc[0])
    n_rep = int(df["n_rep"].max())
    mc_se = float(np.sqrt(level * (1 - level) / n_rep))
    kind, unit = ("aggregated", "aggregate") if aggregated else ("cellwise", "cell")
    axes, worst_cols = (
        (AGG_AXES, AGG_WORST_COLS) if aggregated else (CELL_AXES, WORST_COLS)
    )
    lines = [
        f"# Binding-side {kind} coverage",
        "",
        f"Sweeps: {', '.join(sorted(df['sweep'].unique()))}",
        f"Rows: {len(df)} ({unit} x estimand x scenario) | nominal level {level:g} | "
        f"n_rep {n_rep} | MC se {mc_se:.4f} | "
        f"failure threshold {level - Z_MC * mc_se:.4f}",
        "",
    ]
    for block, sub in df.groupby(list(BLOCK_KEYS), dropna=False, sort=True):
        dgp, n_obs = block
        # An axis the block does not vary would print a one-row table repeating
        # the headline; name it as a constant instead.
        varying = [a for a in SPLIT_AXES if sub[a].nunique() > 1]
        constant = [a for a in SPLIT_AXES if a not in varying]
        lines += [f"## DGP {dgp}, n = {n_obs}", ""]
        if constant:
            held = ", ".join(f"{a} = {sub[a].iloc[0]}" for a in constant)
            lines += [f"Constant in this block: {held}", ""]
        lines += ["### Headline", "", "```", _fmt(binding_summary(sub)), "```", ""]
        if varying:
            lines += ["### Breakdowns", ""]
        for axis in varying:
            lines += [
                f"`{axis}`",
                "",
                "```",
                _fmt(binding_summary(sub, axis)),
                "```",
                "",
            ]
        lines += [f"### Weakest {worst_k} {unit}s", "", "```"]
        lines += [_fmt(worst_cells(sub, worst_k, worst_cols)), "```", ""]
        near = sub[sub["near_cancellation"]]
        if not near.empty:
            lines += [
                "### Near cancellation (left out of the sanity checks)",
                "",
                "```",
                _fmt(near[worst_cols].reset_index(drop=True)),
                "```",
                "",
            ]
        lines += ["### Pattern scan", ""]
        for axis, table in pattern_scan(sub, axes=axes).items():
            lines += [f"`{axis}`", "", "```", _fmt(table), "```", ""]
    lines += ["## Sanity checks", "", "```", _fmt(sanity_checks(df)), "```", ""]
    return "\n".join(lines)


def _default_results() -> list[Path]:
    """Every production sweep directory, in sorted order."""
    return sorted(p for p in Path("results").glob("sweep_*") if p.is_dir())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        nargs="+",
        default=None,
        help="Sweep output directories (default: every results/sweep_*).",
    )
    parser.add_argument(
        "--dgp",
        type=int,
        nargs="+",
        default=None,
        help="Restrict to these DGP numbers (e.g. --dgp 1). Default: all present.",
    )
    parser.add_argument(
        "--worst-k",
        type=int,
        default=10,
        help="Number of weakest cells listed per block (default: 10).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Print the sanity checks only; exit 1 if any fails.",
    )
    parser.add_argument(
        "--aggregated",
        action="store_true",
        help="Evaluate aggregated_coverage.csv (units scheme x aggregation) "
        "instead of the cellwise frame.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Write binding_coverage_summary.csv + binding_worst_cells.csv here "
            "(e.g. results/evaluation, which is gitignored). Default: report only."
        ),
    )
    args = parser.parse_args()

    dirs = args.results or _default_results()
    if not dirs:
        parser.error("no sweep directories found under results/.")

    filename = "aggregated_coverage.csv" if args.aggregated else "cellwise_coverage.csv"
    df = add_binding_side(load_coverage(dirs, filename))
    if args.dgp is not None:
        # Filtered on the loaded rows rather than on directory names, so it works
        # for an explicit --results list and for a sweep mixing DGPs alike.
        df = df[df["dgp_type"].isin(args.dgp)]
        if df.empty:
            parser.error(f"no rows for dgp_type in {args.dgp} under {dirs}.")

    if args.check:
        checks = sanity_checks(df)
        print(_fmt(checks))
        return 0 if bool(checks["ok"].all()) else 1

    print(binding_report(df, worst_k=args.worst_k, aggregated=args.aggregated))

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        if args.aggregated:
            prefix, axes, cols = "binding_aggregated_", AGG_AXES, AGG_WORST_COLS
        else:
            prefix, axes, cols = "binding_", CELL_AXES, WORST_COLS
        summary_path = args.out / f"{prefix}coverage_summary.csv"
        worst_path = args.out / f"{prefix}worst_cells.csv"
        stacked_summary(df, axes=SPLIT_AXES + axes).to_csv(
            summary_path, index=False, lineterminator="\n"
        )
        worst = pd.concat(
            [
                worst_cells(sub, args.worst_k, cols).assign(
                    **dict(zip(BLOCK_KEYS, block, strict=True))
                )
                for block, sub in df.groupby(list(BLOCK_KEYS), dropna=False, sort=True)
            ],
            ignore_index=True,
        )
        worst.to_csv(worst_path, index=False, lineterminator="\n")
        print(f"wrote {summary_path}")
        print(f"wrote {worst_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
