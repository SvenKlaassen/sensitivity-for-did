"""Run a coverage sweep from a YAML config and write result CSVs.

Expands the config's ``grid`` to scenarios, runs the cellwise + aggregated
coverage harnesses for each, and writes ``cellwise_coverage.csv``,
``aggregated_coverage.csv``, ``nuisance_r2.csv`` and ``metadata.yml`` under the
config's ``base.output_dir`` (override with ``--out-dir``). Reruns are
byte-identical (determinism contract).

Usage:
    uv run python scripts/run_sweep.py --config simulations/config/smoke.yaml
    uv run python scripts/run_sweep.py --config simulations/config/smoke.yaml --dry-run
"""

from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path

from did_sensitivity.simulation import (
    expand_scenarios,
    load_config,
    run_simulation,
    save_results,
)

# Benign third-party warnings silenced for the CLI run (message-prefix match,
# PYTHONWARNINGS syntax): doubleml's internal sensitivity-element estimate,
# which this package never reads, and sklearn's cosmetic feature-name nag when
# LGBM predicts on plain arrays (nonlinear arm).
_WARNING_FILTERS = (
    "ignore:The estimated nu2:UserWarning",
    "ignore:X does not have valid feature names:UserWarning",
)


def _silence_known_warnings() -> None:
    """Apply `_WARNING_FILTERS` in this process and in future loky workers.

    Runtime `filterwarnings` covers the parent (oracle fit + serial reps) only;
    joblib's loky workers are fresh interpreters that ignore it but inherit the
    environment, so the same filters are appended to ``PYTHONWARNINGS`` (kept
    additive to any user-set value). Must run before the first ``Parallel``
    call spawns the workers.
    """
    for filt in _WARNING_FILTERS:
        _, message, _ = filt.split(":")
        warnings.filterwarnings("ignore", message=message, category=UserWarning)
    existing = os.environ.get("PYTHONWARNINGS")
    os.environ["PYTHONWARNINGS"] = ",".join(filter(None, [existing, *_WARNING_FILTERS]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="YAML config path.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Override the config's base.output_dir.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=None,
        help="Override base.n_jobs (repetition-loop parallelism; -1 = all cores).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the expanded scenario list and exit without running.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.n_jobs is not None:
        config["base"]["n_jobs"] = args.n_jobs
    scenarios = expand_scenarios(config)

    if args.dry_run:
        print(f"{len(scenarios)} scenario(s) from {args.config}:")
        for i, scen in enumerate(scenarios, 1):
            print(f"  [{i}] {scen}")
        return

    out_dir = args.out_dir or config["base"]["output_dir"]
    _silence_known_warnings()
    results = run_simulation(config, progress=True)
    written = save_results(results, out_dir, config=config)
    for name, path in written.items():
        print(f"wrote {name}: {path}")


if __name__ == "__main__":
    main()
