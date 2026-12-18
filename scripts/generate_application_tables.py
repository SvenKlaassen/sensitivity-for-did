"""Render the LaTeX tables of the hospitalization application.

    uv run python scripts/generate_application_tables.py

Reads the aggregate results that the notebooks in ``applications/dobkin/`` write
to their ``tables/`` folders (committed) and writes the seven tables of the paper:

* ``tables/dobkin/`` (first setting): ``cellwise_estimates_dobkin.tex``,
  ``eventstudy_estimates_dobkin.tex``, ``nuisance_comparison_dobkin.tex``.
* ``tables/dobkin/never_hosp/`` (second setting): the same three and
  ``nuisance_r2_dy_eventtime_dobkin.tex``.

No HRS data are needed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from did_sensitivity.application import (
    cellwise_estimates_table,
    eventstudy_estimates_table,
    nuisance_performance_comparison_table,
    outcome_difference_r2_eventtime_table,
)

# File stem of each learner -> label in the tables, in row order.
LEARNERS = {
    "dummy": "Constant",
    "linear": "Linear and logistic",
    "catboost": "CatBoost",
}

# Subfolder of each setting -> (name in the captions, suffix of the labels).
SETTINGS = {"": ("first", "_first"), "never_hosp": ("second", "")}

_EQUIV = (
    r"The equivalent confounding strength of the covariates $X$ is defined in "
    r"Appendix~\ref{subsec:appdx_dobkin_learners}. "
    r"Estimates and standard errors are in dollars. "
)


def _pool(results: Path, prefix: str) -> pd.DataFrame:
    return pd.concat(
        [pd.read_csv(results / f"{prefix}_{stem}.csv") for stem in LEARNERS],
        ignore_index=True,
    )


def render(results: Path, setting: str, suffix: str) -> dict[str, str]:
    """The tables of one setting, keyed by file stem."""
    summaries = {
        label: json.loads(
            (results / f"nuisance_summary_{stem}.json").read_text(encoding="utf-8")
        )
        for stem, label in LEARNERS.items()
    }
    tables = {
        "cellwise_estimates_dobkin": cellwise_estimates_table(
            _pool(results, "estimates_cellwise"),
            implied=pd.read_csv(results / "implied_values_cellwise.csv"),
            caption=(
                rf"Estimates of the cohort--time effects $ATT(g,t)$ in the {setting} "
                r"setting by learner, with standard errors (SE) and robustness values "
                r"$RV_\mu$ and $RVa_\mu$. " + _EQUIV + r"The first column states the "
                r"cohort $g$, the base period $t_0$ and the evaluation period $t_1$ of "
                r"each cell."
            ),
            label=f"tab:cellwise_estimates_dobkin{suffix}",
        ),
        "eventstudy_estimates_dobkin": eventstudy_estimates_table(
            _pool(results, "estimates_eventstudy"),
            implied=pd.read_csv(results / "implied_values_eventstudy.csv"),
            caption=(
                rf"Event-study aggregates in the {setting} setting by learner, with "
                r"standard errors (SE) and robustness values $RV_\mu$ and $RVa_\mu$. "
                + _EQUIV
                + r"The first column states the event time $e$."
            ),
            label=f"tab:eventstudy_estimates_dobkin{suffix}",
        ),
        "nuisance_comparison_dobkin": nuisance_performance_comparison_table(
            summaries,
            caption=(
                r"Cross-fitted predictive performance by learner in the "
                rf"{setting} setting, averaged over the cohort--time cells. "
                r"The outcome $R^2$ refers to the change $\Delta Y$ given $D$ and $X$, "
                r"and the other two columns refer to the propensity score. The "
                r"constant learner ignores the covariates, so that its outcome $R^2$ "
                r"is the $R^2$ of $D$ alone. The outcome $R^2$ and the pseudo-$R^2$ of "
                r"a cell are set to zero if they are negative."
            ),
            label=f"tab:nuisance_dobkin{suffix}",
            r2_only=True,
        ),
    }
    if setting == "second":
        by_event_time = pd.read_csv(results / "nuisance_r2_dy_eventtime_catboost.csv")
        tables["nuisance_r2_dy_eventtime_dobkin"] = (
            outcome_difference_r2_eventtime_table(
                {"CatBoost": by_event_time},
                caption=(
                    r"Cross-fitted $R^2$ of the change $\Delta Y$ by event time in the "
                    r"second setting: given $D$ alone, given $D$ and $X$, and partial "
                    r"$R^2$ of $X$ given $D$. The outcome regressions use "
                    r"\texttt{CatBoost}, and the cells of each event time are averaged "
                    r"with the event-study weights. Negative values of a cell are set "
                    r"to zero before averaging."
                ),
                label="tab:nuisance_r2_dy_eventtime_dobkin",
                aggregations=("weighted",),
            )
        )
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--application", type=Path, default=Path("applications/dobkin"))
    parser.add_argument("--out", type=Path, default=Path("tables/dobkin"))
    args = parser.parse_args()
    for folder, (setting, suffix) in SETTINGS.items():
        out = args.out / folder
        out.mkdir(parents=True, exist_ok=True)
        results = args.application / folder / "tables"
        for stem, tex in render(results, setting, suffix).items():
            path = out / f"{stem}.tex"
            path.write_text(tex, encoding="utf-8")
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
