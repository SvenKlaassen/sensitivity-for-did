"""Produce the committed per-design population artifacts under ``results/oracle/``.

One large draw per design cell -- ``(dgp_type, assignment_method,
control_group)`` from the ``oracle`` block of ``simulations/config/design.yaml``
-- yields everything the coverage sweeps treat as a population constant, so the
sweeps draw no population sample of their own:

    oracle_params_{stem}.csv   cellwise sensitivity parameters (wide, prefixed
                               per estimand), the calibration inputs, and the
                               R2 without and with the confounder per cell
    true_effects_{stem}.csv    population cell targets theta_k per estimand
    agg_weights_{stem}_{agg}.csv  doubleml's aggregation weights over cells, one
                               file per aggregation scheme
    <each of the above>.meta.yml  provenance sidecar the consumers check

plus, under ``tables/oracle/``, the paper-facing rendering

    oracle_params_{stem}.tex   the same table as a complete LaTeX environment,
                               ready to \\input (long: one row per cell x estimand)

``stem`` follows ``did_sensitivity.simulation.oracle_stem``
(e.g. ``dgp1_seq_nt``: simultaneous carries no token, ``nt`` = never-treated
control). The design parameters (mu2, gamma, eps_scale, seed, estimands,
aggregation) are read from ``design.yaml`` and never restated here.

Nothing here is fitted: the oracle sensitivity parameters are closed forms in
the DGP's own quantities, and the true effects and aggregation weights need
only the draw plus one constant-learner fit. ``--targets-only`` emits just
those two families, leaving the committed ``oracle_params_*`` untouched;
``--weights-only`` emits only the aggregation weights, e.g. to add a scheme
without rewriting the other artifacts or their sidecars. For a quick trial that
leaves the committed outputs alone, pass a smaller ``--n-obs`` (e.g. 100000)
together with ``--out-dir scratchpad/oracle``.

Usage:
    uv run python scripts/compute_oracle_params.py
    uv run python scripts/compute_oracle_params.py --targets-only
    uv run python scripts/compute_oracle_params.py --tables-only
    uv run python scripts/compute_oracle_params.py --weights-only --aggregations group
    uv run python scripts/compute_oracle_params.py --control-groups not_yet_treated
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

from did_sensitivity.dgps import DEFAULT_X_COLS, make_confounded_did_data
from did_sensitivity.sensitivity import cs_cell_grid, oracle_sensitivity_parameters
from did_sensitivity.simulation import (
    aggregation_structure,
    load_config,
    oracle_stem,
    true_cell_effects,
)
from did_sensitivity.simulation.io import _package_version

DEFAULT_DESIGN = Path("simulations/config/design.yaml")
# Rendered LaTeX is a paper artifact, not a simulation output, so it lives under
# the tracked top-level ``tables/`` tree beside ``figures/`` rather than next to
# the CSVs it is derived from (same split as ``scripts/generate_coverage_tables.py``).
DEFAULT_TABLES_DIR = Path("tables/oracle")

# Cell-level (estimand-independent) columns, shown on the first row of each
# cell block: keys, the outcome-side ratio cf_y = R^2_{Y-g_s~g-g_s,k}, the
# short residual variance and the cell size. The three keys print as one tuple
# column to keep the rendered table inside the AER text block.
CELL_COLUMNS = [
    ("g", r"$g$", "{:.0f}"),
    ("t_pre", r"$t_0$", "{:.0f}"),
    ("t_eval", r"$t_1$", "{:.0f}"),
    ("cf_y", r"$R^2_{Y-g_s\sim g-g_s,k}$", "{:.3f}"),
    ("sigma2_s", r"$\sigma_{s,k}^2$", "{:.3f}"),
    ("n_obs", r"$n_k$", "{:.0f}"),
]

# Estimand-level columns, one row per estimand within each cell block; read
# from the prefixed oracle frame ({e}_cf_d etc.). The mu^2 column is labelled
# mu^2_k (the values are mu^2, not mu).
ESTIMAND_COLUMNS = [
    ("cf_d", r"$1-R^2_{\alpha\sim\alpha_s,k}$", "{:.3f}"),  # printed as 1 - cf_d
    ("rho", r"$\rho_k$", "{:.3f}"),
    ("mu2", r"$\mu^2_k$", "{:.3f}"),
    ("nu2_s", r"$\nu_{s,k}^2$", "{:.3f}"),
    ("nu2", r"$\nu_k^2$", "{:.3f}"),
]

TEX_HEADERS = (
    [r"$(g, t_0, t_1)$"]
    + ["Estimand"]
    + [CELL_COLUMNS[3][1]]  # R2_Y
    + [head for _, head, _ in ESTIMAND_COLUMNS[:3]]  # 1-R2_alpha, rho, mu2
    + [CELL_COLUMNS[4][1]]  # sigma2_s
    + [head for _, head, _ in ESTIMAND_COLUMNS[3:]]  # nu2_s, nu2
    + [CELL_COLUMNS[5][1]]  # n_k
)

# Column alignment: leftmost cohort column flush left, the rest centered.
TEX_COLSPEC = "l" + "c" * (len(TEX_HEADERS) - 1)


def _write_artifact(frame, path: Path, provenance: dict) -> None:
    """Write one artifact CSV plus its provenance sidecar.

    ``lineterminator="\\n"`` matches ``simulation/io.py`` so reruns are
    byte-identical on every platform; the wall-clock tag lives only in the
    sidecar, never in the determinism-checked CSV.
    """
    frame.to_csv(path, index=False, lineterminator="\n")
    sidecar = path.with_suffix(".meta.yml")
    with sidecar.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(provenance, fh, sort_keys=True, default_flow_style=False)
    print(f"wrote {path} and {sidecar}")


def _cell_block(row, estimands) -> list[str]:
    """TeX rows for one cell: one row per estimand, shared values on the first."""
    shared = {col: fmt.format(row[col]) for col, _, fmt in CELL_COLUMNS}
    blank = dict.fromkeys(shared, "")
    lines = []
    for i, est in enumerate(estimands):
        cell = shared if i == 0 else blank
        prefix = est.lower() + "_"
        est_vals = []
        for col, _, fmt in ESTIMAND_COLUMNS:
            val = row[prefix + col]
            if col == "cf_d":
                val = 1.0 - val
            est_vals.append(fmt.format(val))
        key = (
            f"({shared['g']}, {shared['t_pre']}, {shared['t_eval']})" if i == 0 else ""
        )
        fields = (
            [key]
            + [est]
            + [cell["cf_y"]]
            + est_vals[:3]
            + [cell["sigma2_s"]]
            + est_vals[3:]
            + [cell["n_obs"]]
        )
        lines.append(" & ".join(fields) + r" \\")
    return lines


def _write_oracle_tex(res, path: Path, estimands, meta: dict) -> None:
    """The oracle parameter table as a complete, ready-to-input LaTeX environment.

    Caption and notes use the paper's wording, never code names
    (``.claude/rules/notation.md``); ``meta`` is the provenance sidecar.
    """
    header = " & ".join(TEX_HEADERS) + r" \\"
    body: list[str] = []
    for i, (_, row) in enumerate(res.iterrows()):
        if i > 0:
            body.append(r"\midrule")
        body.extend(_cell_block(row, estimands))
    n_str = f"{int(meta['n_obs']):,}".replace(",", "{,}")  # LaTeX thousands separator
    notes = (
        f"Computed on one draw of ${n_str}$ units with "
        rf"$\mu^2={meta['mu2']:g}$, $\gamma={meta['gamma']:g}$ and "
        rf"$\sigma_\varepsilon={meta['eps_scale']:g}$."
    )
    caption = (
        f"Oracle Sensitivity Parameters ({meta['assignment_method']} assignment, "
        f"{meta['control_group'].replace('_', '-')} controls)"
    )
    tex = "\n".join(
        [
            r"\begin{table}[!t]",
            rf"\caption{{{caption}}}",
            rf"\label{{tab:{path.stem}}}",
            r"\small",
            r"\setlength{\tabcolsep}{3pt}",
            r"\renewcommand{\arraystretch}{0.9}",
            rf"\begin{{tabular}}{{{TEX_COLSPEC}}}",
            r"\toprule",
            header,
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\begin{tablenotes}",
            notes,
            r"\end{tablenotes}",
            r"\end{table}",
        ]
    )
    path.write_text(tex + "\n", encoding="utf-8")


def _run_design_cell(
    dgp_type: int,
    assignment_method: str,
    control_group: str,
    design: dict,
    n_obs: int,
    aggregations: list[str],
    estimands: list[str],
    targets_only: bool,
    weights_only: bool,
    out_dir: Path,
    tables_dir: Path,
) -> None:
    """All artifacts for one ``(dgp_type, assignment, control_group)`` design cell."""
    stem = oracle_stem(dgp_type, assignment_method, control_group)
    seed = int(design["seed_master"])
    print(
        f"\n=== {stem}: n={n_obs:,}, mu2={design['mu2']}, gamma={design['gamma']}, "
        f"eps_scale={design['eps_scale']}, seed={seed} ===",
        flush=True,
    )

    df = make_confounded_did_data(
        n_obs=n_obs,
        dgp_type=dgp_type,
        mu2=design["mu2"],
        gamma=design["gamma"],
        eps_scale=design["eps_scale"],
        time_type="float",
        assignment_method=assignment_method,
        seed=seed,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    provenance = {
        "dgp_type": dgp_type,
        "assignment_method": assignment_method,
        "control_group": control_group,
        "mu2": float(design["mu2"]),
        "gamma": float(design["gamma"]),
        "eps_scale": float(design["eps_scale"]),
        "n_obs": int(n_obs),
        "seed": seed,
        "package_version": _package_version(),
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }

    # --- Population targets: the draw plus one constant-learner fit, no boosting.
    if not weights_only:
        cells = cs_cell_grid(df)
        truth = true_cell_effects(df, estimands, cells, control_group)
        _write_artifact(
            truth,
            out_dir / f"true_effects_{stem}.csv",
            {**provenance, "estimands": list(estimands)},
        )

    for aggregation in aggregations:
        weights = aggregation_structure(
            df, tuple(design["x_cols"]), control_group, seed, aggregation
        )
        _write_artifact(
            weights,
            out_dir / f"agg_weights_{stem}_{aggregation}.csv",
            {**provenance, "aggregation": aggregation},
        )

    if targets_only or weights_only:
        return

    # --- Oracle sensitivity parameters: closed forms, no fitting.
    res = oracle_sensitivity_parameters(
        df,
        estimand=estimands,
        mu2=design["mu2"],
        gamma=design["gamma"],
        assignment_method=assignment_method,
        control_group=control_group,
    )
    _write_artifact(
        res,
        out_dir / f"oracle_params_{stem}.csv",
        {**provenance, "estimands": list(estimands)},
    )
    tables_dir.mkdir(parents=True, exist_ok=True)
    _write_oracle_tex(
        res,
        tables_dir / f"oracle_params_{stem}.tex",
        estimands,
        provenance,
    )

    print(res.round(3).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--design",
        type=Path,
        default=DEFAULT_DESIGN,
        help=f"shared design declaration (default {DEFAULT_DESIGN})",
    )
    parser.add_argument(
        "--n-obs",
        type=int,
        default=None,
        help="override the design's oracle draw size",
    )
    parser.add_argument(
        "--dgps",
        default=None,
        help="comma-separated DGP types (default: the design's oracle.dgp_types)",
    )
    parser.add_argument(
        "--control-groups",
        default=None,
        help="comma-separated control groups (default: the design's "
        "oracle.control_groups). Use this to add a not_yet_treated stem without "
        "re-running the committed never-treated ones.",
    )
    emit = parser.add_mutually_exclusive_group()
    emit.add_argument(
        "--targets-only",
        action="store_true",
        help="emit only true_effects_* and agg_weights_*, leaving the committed "
        "oracle_params_* untouched",
    )
    emit.add_argument(
        "--tables-only",
        action="store_true",
        help="re-render tables/oracle/*.tex from the committed oracle_params_* CSVs "
        "and sidecars, without a new draw (e.g. after a caption change)",
    )
    emit.add_argument(
        "--weights-only",
        action="store_true",
        help="emit only agg_weights_*, leaving every other committed artifact "
        "untouched (e.g. to add a scheme with --aggregations)",
    )
    parser.add_argument(
        "--aggregations",
        default=None,
        help="comma-separated aggregation schemes for agg_weights_* (default: the "
        "design's base.aggregation)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="data output directory (default: the design's base.oracle_dir)",
    )
    parser.add_argument(
        "--out-tables",
        type=Path,
        default=DEFAULT_TABLES_DIR,
        help=f"LaTeX table directory (default {DEFAULT_TABLES_DIR})",
    )
    args = parser.parse_args()

    config = load_config(args.design)
    base, spec = config["base"], config["oracle"]
    design = {
        "mu2": base["mu2"],
        "gamma": base["gamma"],
        "eps_scale": base["eps_scale"],
        "seed_master": base["seed_master"],
        "x_cols": DEFAULT_X_COLS,
    }
    estimands = list(base["estimand"])
    if args.aggregations is not None:
        aggregations = [x.strip() for x in args.aggregations.split(",")]
    elif isinstance(base["aggregation"], str):
        aggregations = [base["aggregation"]]
    else:
        aggregations = list(base["aggregation"])
    n_obs = args.n_obs if args.n_obs is not None else int(spec["n_obs"])
    dgp_types = (
        [int(x) for x in args.dgps.split(",")]
        if args.dgps is not None
        else list(spec["dgp_types"])
    )
    control_groups = (
        [x.strip() for x in args.control_groups.split(",")]
        if args.control_groups is not None
        else list(spec["control_groups"])
    )
    out_dir = args.out_dir or Path(base["oracle_dir"])

    if args.tables_only:
        args.out_tables.mkdir(parents=True, exist_ok=True)
        for dgp_type in dgp_types:
            for assignment_method in spec["assignment_methods"]:
                for control_group in control_groups:
                    stem = oracle_stem(dgp_type, assignment_method, control_group)
                    csv = out_dir / f"oracle_params_{stem}.csv"
                    meta = yaml.safe_load(
                        csv.with_suffix(".meta.yml").read_text(encoding="utf-8")
                    )
                    path = args.out_tables / f"oracle_params_{stem}.tex"
                    _write_oracle_tex(
                        pd.read_csv(csv), path, list(meta["estimands"]), meta
                    )
                    print(f"wrote {path}")
        return

    for dgp_type in dgp_types:
        for assignment_method in spec["assignment_methods"]:
            for control_group in control_groups:
                _run_design_cell(
                    dgp_type,
                    assignment_method,
                    control_group,
                    design,
                    n_obs,
                    aggregations,
                    estimands,
                    args.targets_only,
                    args.weights_only,
                    out_dir,
                    args.out_tables,
                )


if __name__ == "__main__":
    main()
