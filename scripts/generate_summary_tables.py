"""Render the cross-design coverage summary tables from several sweep results.

    uv run python scripts/generate_summary_tables.py \
        --results results/sweep_dgp1 results/sweep_dgp1_nyt \
                  results/sweep_dgp1_seq results/sweep_dgp1_seq_nyt

Writes ``tables/summary/coverage_summary_n{n_obs}.tex`` for every sample size
present (``--n-obs`` narrows to one). The sweeps differ in the assignment
mechanism and the control group, which a sweep may fix in its ``base`` block
rather than write as a column, so those columns are filled from each
``metadata.yml``. Only the oracle calibration arm enters the summary, because
only there does the true effect lie on one endpoint.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from did_sensitivity.visualization import coverage_summary, coverage_summary_table

# Scenario columns, with the default a sweep uses when it does not write them.
_SCENARIO_DEFAULTS = {
    "assignment_method": "simultaneous",
    "control_group": "never_treated",
    "nuisance": "linear",
    "sensitivity_input": "oracle",
    "r2_alpha_source": "from_mu2",
}


def _load(dirs: list[Path], filename: str) -> tuple[pd.DataFrame, dict]:
    """Pool one coverage CSV over the sweeps; also return the shared settings."""
    frames, settings = [], set()
    for directory in dirs:
        base = yaml.safe_load((directory / "metadata.yml").read_text(encoding="utf-8"))
        base = base["config"]["base"]
        frame = pd.read_csv(directory / filename)
        for column, default in _SCENARIO_DEFAULTS.items():
            if column not in frame.columns:
                frame[column] = base.get(column, default)
        if "aggregation" in frame.columns and "scheme" not in frame.columns:
            frame["scheme"] = "eventstudy"
        frames.append(frame)
        settings.add((float(base.get("level", 0.90)), int(base["n_rep"])))
    if len(settings) != 1:
        raise ValueError(f"sweeps differ in level or n_rep: {sorted(settings)}")
    level, n_rep = settings.pop()
    pooled = pd.concat(frames, ignore_index=True)
    return pooled[pooled["sensitivity_input"] == "oracle"], {
        "level": level,
        "n_rep": n_rep,
    }


def _thousands(n: int) -> str:
    """LaTeX thousands separator: 5000 -> 5{,}000."""
    return f"{n:,}".replace(",", "{,}")


def _notes(summary: pd.DataFrame, level: float, n_rep: int) -> str:
    n_sf = int(summary["eventstudy_n_sign_free"].max())
    text = (
        "Coverage of the one-sided confidence intervals "
        rf"at level ${level}$ at the endpoint on which the true effect lies, "
        rf"over ${_thousands(n_rep)}$ replications. "
        "Cells, event-study aggregates and group aggregates each pool the ATE, "
        "the ATT and the ATU. "
        "Unadjusted: mean coverage of the standard confidence interval "
        "in the cells, and se/sd of the estimated short parameter. "
        "se/sd: median over the units of the ratio of the mean estimated standard "
        "error of the estimated endpoint (under Unadjusted, of the estimated short "
        "parameter) to its Monte Carlo standard deviation."
    )
    if n_sf:
        text += (
            " Event-study aggregates whose interval uses the standard error that does "
            "not depend on the sign of the aggregated bias in at least half of the "
            f"replications (at most {n_sf} per design) are left out."
        )
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, nargs="+", required=True)
    parser.add_argument("--n-obs", type=int, default=None)
    parser.add_argument("--out", type=Path, default=Path("tables/summary"))
    args = parser.parse_args()

    cw, meta = _load(args.results, "cellwise_coverage.csv")
    ag, meta_ag = _load(args.results, "aggregated_coverage.csv")
    if meta != meta_ag:
        raise ValueError("cellwise and aggregated frames differ in level or n_rep")
    n_values = sorted(int(n) for n in cw["n_obs"].unique())
    if args.n_obs is not None:
        n_values = [args.n_obs]
    args.out.mkdir(parents=True, exist_ok=True)
    for n_obs in n_values:
        summary = coverage_summary(
            cw[cw["n_obs"] == n_obs], ag[ag["n_obs"] == n_obs], level=meta["level"]
        )
        tex = coverage_summary_table(
            summary,
            caption=(
                "Coverage at the Binding Endpoint across Designs "
                f"($n = {_thousands(n_obs)}$)"
            ),
            label=f"tab:coverage_summary_n{n_obs}",
            notes=_notes(summary, meta["level"], meta["n_rep"]),
        )
        path = args.out / f"coverage_summary_n{n_obs}.tex"
        path.write_text(tex, encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
