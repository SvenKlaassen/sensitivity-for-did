"""Render the cellwise and aggregated coverage tables from sweep results.

Reads the coverage CSVs + ``metadata.yml`` written by ``run_sweep.py`` and
renders, deterministically (no timestamps; rerunning is byte-identical):

    n{n_obs}/{cellwise,{agg}}_coverage_{nuisance}_{arm}_{source}.tex

where ``source`` is the ``r2_alpha_source`` route and ``{agg}`` names the
aggregation scheme: ``aggregated`` for the event study, ``aggregated_group`` for
cohorts. Scenario combinations and schemes are read off the coverage frames, so
grid cells the runner never ran are skipped.

The sweep's sample-size rungs are rendered one per ``n{n_obs}/``
subdirectory -- the stems carry the scenario axes only, so sharing a directory
would silently double every table block. ``--n-obs`` renders a single rung.

Fast (CSV reads only, no fitting). The cross-design summary tables come from
``scripts/generate_summary_tables.py``; the figures from the notebooks.

Usage:
    uv run python scripts/generate_coverage_tables.py
    uv run python scripts/generate_coverage_tables.py --results results/sweep_dgp1
    uv run python scripts/generate_coverage_tables.py --n-obs 5000

By default, tables are written under ``tables/<sweep_name>/``, where
``<sweep_name>`` is the basename of ``--results``. They are tracked paper
artifacts, so they are never written back into the ``results/`` tree they are
derived from.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from did_sensitivity.visualization import (
    aggregated_coverage_table,
    cellwise_coverage_table,
)

# Table captions and notes use the paper's wording (appendix-montecarlo.tex,
# subsec:app:add_coverage), never code names (.claude/rules/notation.md).
# Treatment-side route -> tablenotes fragment.
_ROUTE_NOTES = {
    "from_mu2": r"$R^2_{\alpha\sim\alpha_s,k}$ estimated at $\mu_k^2$",
    "from_r_mu2": r"$R^2_{\alpha\sim\alpha_s,k}$ at its oracle value",
}

# Nuisance learners -> caption fragment.
_NUISANCE_TEXT = {
    "linear": "least squares and logistic regression",
    "nonlinear": "gradient-boosted learners",
}

# Sensitivity-input arm -> tablenotes fragment.
_ARM_TEXT = {
    "oracle": "oracle sensitivity inputs",
    "posited": "posited sensitivity inputs",
}

# Column definitions shared by the cellwise and aggregated tables; the headers
# are set in ``visualization.tables._two_row_header``.
_COLUMN_NOTES = "Length: mean distance from the short estimate to the confidence limit."

# The scenario axes, in the order they key every output name.
_AXES = ["nuisance", "sensitivity_input", "r2_alpha_source"]

# Aggregation scheme -> (output-name stem, caption title). The event-study stem
# keeps its original name, which the paper \inputs.
_SCHEMES = {
    "eventstudy": ("aggregated", "Event-Study"),
    "group": ("aggregated_group", "Group"),
    "time": ("aggregated_time", "Calendar-Time"),
}

# Control group -> (caption text, LaTeX-label token).
_CONTROL_LABEL = {
    "never_treated": ("never-treated", "nt"),
    "not_yet_treated": ("not-yet-treated", "nyt"),
}

# Assignment mechanism -> (caption text, LaTeX-label token). The simultaneous
# mechanism carries no token, matching ``simulation.oracle_stem``, so the
# existing simultaneous labels are unchanged.
_ASSIGNMENT_LABEL = {
    "simultaneous": ("simultaneous", ""),
    "sequential": ("sequential", "seq"),
}


def _combos(frame: pd.DataFrame, cols: list[str]) -> list[tuple]:
    """Scenario combinations present in the frame, first-appearance order.

    Read off the data rather than crossed, so grid cells the runner drops
    (``posited`` x ``from_r_mu2``) never produce an empty slice.
    """
    return [tuple(row) for row in frame[cols].drop_duplicates().to_numpy()]


def _slice(frame: pd.DataFrame, cols: list[str], combo: tuple) -> pd.DataFrame:
    """The frame restricted to one combination."""
    mask = pd.Series(True, index=frame.index)
    for col, value in zip(cols, combo, strict=True):
        mask &= frame[col] == value
    return frame[mask]


def _thousands(n: int) -> str:
    """LaTeX thousands separator: 5000 -> 5{,}000."""
    return f"{n:,}".replace(",", "{,}")


def _notes(base: dict, nuisance: str, arm: str, source: str) -> str:
    """Table notes in words: design, estimation and the column definitions."""
    n_rep, level = int(base["n_rep"]), float(base["level"])
    mu2, gamma = base["mu2"], base["gamma"]
    return (
        f"Coverage of the true effect at level ${level:.2f}$ over "
        rf"${_thousands(n_rep)}$ replications, $\mu^2={mu2}$, $\gamma={gamma}$, "
        f"{_ARM_TEXT[arm]}, {_ROUTE_NOTES[source]}. " + _COLUMN_NOTES
    )


def _dgp_label(frame: pd.DataFrame) -> int:
    """The sweep's single DGP number, read from the coverage frame."""
    values = frame["dgp_type"].unique()
    if len(values) != 1:
        raise ValueError(f"expected a single dgp_type, got {values!r}")
    return int(values[0])


def _design_label(frame: pd.DataFrame, column: str, mapping: dict) -> tuple[str, str]:
    """A design axis held constant by the sweep, as (caption text, label token).

    ``_AXES`` deliberately excludes ``control_group`` and ``assignment_method``
    -- one sweep, one of each -- so a frame mixing values would write every
    table twice under the same name, the second silently overwriting the first.
    Raising here is what keeps those axes out of the output names.

    They must still reach the *caption and label*: the sweeps differ only in
    these axes, so without them the sequential and not-yet-treated tables carry
    the same ``\\label`` as their simultaneous never-treated twins and cannot be
    ``\\input`` into the same document.
    """
    values = frame[column].unique()
    if len(values) != 1:
        raise ValueError(f"expected a single {column}, got {values!r}")
    return mapping[str(values[0])]


def _n_values(frame: pd.DataFrame, requested: int | None) -> list[int]:
    """Sample-size rungs to render, ascending; ``--n-obs`` narrows to one.

    Unlike the other non-``_AXES`` scenario columns, ``n_obs`` is rendered rather
    than asserted single-valued: each rung gets its own output subdirectory, so
    the rungs never share a name.
    """
    values = sorted(int(v) for v in frame["n_obs"].unique())
    if requested is None:
        return values
    if requested not in values:
        raise ValueError(f"--n-obs {requested} is not among the sweep's rungs {values}")
    return [requested]


def _default_tables_dir(results_dir: Path) -> Path:
    """Default table directory namespaced by sweep/results folder.

    Rendered LaTeX is a paper artifact, not a simulation output, so it lives
    under the tracked top-level ``tables/`` tree beside ``figures/`` rather than
    inside the (largely gitignored) ``results/`` tree it is derived from.
    """
    return Path("tables") / results_dir.name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results/sweep_dgp1"),
        help="Sweep output directory (CSVs + metadata.yml).",
    )
    parser.add_argument(
        "--out-tables",
        type=Path,
        default=None,
        help="Table output directory (default: tables/<basename of --results>).",
    )
    parser.add_argument(
        "--n-obs",
        type=int,
        default=None,
        help="Render this sample-size rung only (default: every rung present).",
    )
    args = parser.parse_args()
    out_tables = args.out_tables or _default_tables_dir(args.results)

    cw = pd.read_csv(args.results / "cellwise_coverage.csv")
    ag = pd.read_csv(args.results / "aggregated_coverage.csv")
    if "scheme" not in ag.columns:  # written before the sweep had several schemes
        ag["scheme"] = "eventstudy"
    schemes = list(dict.fromkeys(ag["scheme"]))
    meta = yaml.safe_load((args.results / "metadata.yml").read_text(encoding="utf-8"))
    base = meta["config"]["base"]

    written: list[Path] = []
    dgp = _dgp_label(cw)
    control_text, control_token = _design_label(cw, "control_group", _CONTROL_LABEL)
    assign_text, assign_token = _design_label(
        cw, "assignment_method", _ASSIGNMENT_LABEL
    )
    # Empty token for the simultaneous default, so its labels stay as they were.
    stem_tokens = "_".join(t for t in (assign_token, control_token) if t)

    for n_obs in _n_values(cw, args.n_obs):
        # One rung per output subdirectory: the file stems carry the scenario
        # axes only, so two rungs would otherwise collide on every name.
        tabs_n = out_tables / f"n{n_obs}"
        tabs_n.mkdir(parents=True, exist_ok=True)
        cw_n = cw[cw["n_obs"] == n_obs]
        ag_n = {s: ag[(ag["n_obs"] == n_obs) & (ag["scheme"] == s)] for s in schemes}
        builders = [("cellwise", cw_n, cellwise_coverage_table, "Cellwise", {})]
        for s in schemes:
            stem, title = _SCHEMES[s]
            builders.append(
                (stem, ag_n[s], aggregated_coverage_table, title, {"scheme": s})
            )

        for combo in _combos(cw_n, _AXES):
            nuisance, arm, source = combo
            for name, frame, build, title, extra in builders:
                tex = build(
                    _slice(frame, _AXES, combo),
                    caption=(
                        f"{title} Coverage ({assign_text} assignment, "
                        f"{control_text} controls, $n = {_thousands(n_obs)}$, "
                        f"{_NUISANCE_TEXT[nuisance]})"
                    ),
                    label=(
                        f"tab:{name}_coverage_dgp{dgp}_n{n_obs}_{nuisance}_"
                        f"{stem_tokens}_{arm}_{source}"
                    ),
                    notes=_notes(base, nuisance, arm, source),
                    **extra,
                )
                path = tabs_n / f"{name}_coverage_{nuisance}_{arm}_{source}.tex"
                path.write_text(tex, encoding="utf-8")
                written.append(path)

    for path in written:
        print(path)


if __name__ == "__main__":
    main()
