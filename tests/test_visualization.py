"""Functional tests of the visualization layer (minimal policy).

One end-to-end pass per audience: the application-ready bounds plots driven by
a real (small) fit through the oracle-free posited-scalars path, and the
simulation-only coverage tables driven by a tiny synthetic coverage frame.
"""

import itertools

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.stats import norm

from did_sensitivity.dgps import make_confounded_did_data
from did_sensitivity.sensitivity import (
    aggregated_robustness_values,
    cs_cell_grid,
    fit_cellwise,
    normalize_sensitivity,
    robustness_values,
)
from did_sensitivity.sensitivity.cellwise import (
    _extract_cell_predictions,
    _fit_did_multi,
)
from did_sensitivity.visualization import (
    aggregated_coverage_table,
    cellwise_coverage_table,
    covariate_r2_table,
    coverage_summary,
    coverage_summary_table,
    overlay_true_effects,
    plot_cellwise_bounds,
    plot_eventstudy_bounds,
    plot_robustness_values,
)

matplotlib.use("Agg")  # headless backend for the test run


def test_bounds_plots_from_posited_fit():
    """Bounds plots render from a fit fed only posited scalars (no oracle)."""
    df = make_confounded_did_data(
        n_obs=500, dgp_type=1, mu2=0.1, gamma=2.5, time_type="float", seed=42
    )
    sens = normalize_sensitivity(
        {"R2_y": 0.04, "rho": 1.0, "mu2": 0.1},
        cs_cell_grid(df),
        r2_alpha_source="from_mu2",
    )
    result = fit_cellwise(df, sens, r2_alpha_source="from_mu2", seed=42)
    agg = result.aggregate("eventstudy")

    ax = plot_eventstudy_bounds(agg)
    assert ax.figure is not None
    overlay_true_effects(ax, np.zeros(len(agg)))  # separate simulation-only step
    labels = [t.get_text() for t in ax.figure.legends[0].get_texts()]
    assert "True effect" in labels and "Identified set" in labels
    # Universal base period: e = -1 carries no cell, so it is drawn as a zero.
    assert -1.0 not in agg["aggregation"].astype(float).to_numpy()
    assert "Reference period (normalized)" in labels
    assert -1.0 in ax.get_xticks()
    assert -1.0 not in ax._bounds_x  # overlays stay aligned with the frame

    axes_cell = plot_cellwise_bounds(result.bounds)
    assert len(axes_cell) == result.bounds["g"].nunique()  # one row per cohort
    overlay_true_effects(axes_cell, np.zeros(len(result.bounds)))
    labels = [t.get_text() for t in axes_cell[0].figure.legends[0].get_texts()]
    assert "True effect" in labels and "Treatment start" in labels
    assert "Reference period (normalized)" in labels

    # Nothing is drawn where the grid already estimates the baseline position.
    ax_no_ref = plot_eventstudy_bounds(agg, reference=float(agg["aggregation"].iloc[0]))
    assert "Reference period (normalized)" not in [
        t.get_text() for t in ax_no_ref.figure.legends[0].get_texts()
    ]
    plt.close("all")


def test_robustness_values_plot():
    """RV_mu/RVa_mu render one line per cohort plus the aggregate, by event time."""
    df = make_confounded_did_data(
        n_obs=800, dgp_type=1, mu2=0.1, gamma=2.5, time_type="float", seed=42
    )
    dml = _fit_did_multi(df, ("X1", "X2", "X3", "X4"), "never_treated", 42)
    gt = list(dml.gt_combinations)
    cell_diagnostics = [_extract_cell_predictions(dml, k) for k in range(len(gt))]

    rv_cellwise = robustness_values(cell_diagnostics, gt, estimand="ATT", rho=1.0)
    rv_agg = aggregated_robustness_values(
        cell_diagnostics, gt, dml, aggregation="eventstudy", estimand="ATT", rho=1.0
    )
    n_cohorts = rv_cellwise["g"].nunique()

    for value in ("rv_mu", "rva_mu"):
        ax = plot_robustness_values(rv_cellwise, rv_agg, value=value)
        assert ax.figure is not None
        assert len(ax.lines) == n_cohorts + 1  # one per cohort + the aggregate
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert "Event-study aggregate" in labels
        assert all(f"$g = {g:g}$" in labels for g in rv_cellwise["g"].unique())
    plt.close("all")


def _synthetic_coverage(aggregated: bool) -> pd.DataFrame:
    units = [(-1.0,), (0.0,)] if aggregated else [(2.0, 0.0, 1.0), (3.0, 1.0, 2.0)]
    key_cols = ["aggregation"] if aggregated else ["g", "t_pre", "t_eval"]
    rows = []
    rng = np.random.default_rng(0)
    for unit, est, nuis, arm in itertools.product(
        units, ["ATE", "ATT"], ["linear", "nonlinear"], ["oracle", "posited"]
    ):
        rows.append(
            dict(zip(key_cols, unit, strict=True))
            | {"estimand": est, "nuisance": nuis, "sensitivity_input": arm}
            | {
                col: rng.uniform(0.05, 0.95)
                for col in (
                    "sensitivity_lower_coverage",
                    "sensitivity_upper_coverage",
                    "standard_lower_coverage",
                    "standard_upper_coverage",
                    "sensitivity_lower_length",
                    "sensitivity_upper_length",
                    "standard_ci_half_length",
                    "theta_s_bias",
                )
            }
        )
    return pd.DataFrame(rows)


def test_coverage_tables():
    """LaTeX coverage tables build from the coverage-frame schema."""
    cw = _synthetic_coverage(aggregated=False)
    ag = _synthetic_coverage(aggregated=True)

    oracle_cw = cw[cw["sensitivity_input"] == "oracle"]
    tex = cellwise_coverage_table(
        oracle_cw[oracle_cw["nuisance"] == "linear"],
        caption="Cellwise",
        label="tab:cw",
        notes="n",
    )
    assert tex.startswith(r"\begin{table}") and r"\end{table}" in tex
    assert "ATT" in tex and r"\cmidrule" in tex
    ag_lin = ag[(ag["nuisance"] == "linear") & (ag["sensitivity_input"] == "oracle")]
    tex_ag = aggregated_coverage_table(ag_lin, caption="Aggregated", label="tab:ag")
    assert "Event $e$" in tex_ag and "ATE" in tex_ag

    # Cross-design summary: binding endpoint picked by the sign of the bias.
    design = {"assignment_method": "simultaneous", "control_group": "never_treated"}
    extra = {
        "r2_alpha_source": "from_mu2",
        "n_rep": 2000,
        "theta_s_std": 0.1,
        "sens_half_width": 0.02,
        "sensitivity_lb_std": 0.1,
        "sensitivity_ub_std": 0.2,
    }
    cw_s = oracle_cw.assign(**design, **extra)
    cw_s["theta_s_bias"] = np.where(cw_s["g"] == 2.0, 1.0, -1.0)
    ag_s = ag[ag["sensitivity_input"] == "oracle"].assign(
        **design, **extra, scheme="group", sign_free_share=0.0
    )
    summary = coverage_summary(cw_s, ag_s, level=0.9)
    lin = cw_s[cw_s["nuisance"] == "linear"]
    binding = np.where(
        lin["theta_s_bias"] > 0,
        lin["sensitivity_lower_coverage"],
        lin["sensitivity_upper_coverage"],
    )
    row = summary[summary["nuisance"] == "linear"].iloc[0]
    assert np.isclose(row["cell_mean"], binding.mean())
    assert np.isclose(row["cell_min"], binding.min())
    # Endpoint se/sd: mean endpoint se recovered from the split length.
    low = lin["theta_s_bias"] > 0
    length = np.where(
        low, lin["sensitivity_lower_length"], lin["sensitivity_upper_length"]
    )
    ratio = (length - 0.02) / norm.ppf(0.9) / np.where(low, 0.1, 0.2)
    assert np.isclose(row["cell_se_sd"], np.median(ratio))
    std_ratio = lin["standard_ci_half_length"] / norm.ppf(0.9) / 0.1
    assert np.isclose(row["cell_std_se_sd"], np.median(std_ratio))
    tex_sum = coverage_summary_table(summary, caption="Summary", label="tab:sum")
    assert "Panel A" in tex_sum and "Panel B" not in tex_sum
    assert "Boosted" in tex_sum and "Group" in tex_sum

    # Covariate R2: the long value follows from the short one and the strength.
    cells = pd.DataFrame({"g": [2.0, 2.0], "t_pre": [1.0, 1.0], "t_eval": [2.0, 3.0]})
    r2 = {"r2_y_dx": 0.5, "r2_d_x": 0.2, "mcfadden": 0.1}
    learners = [
        cells.assign(nuisance=nuis, **{f"{k}_mean": v for k, v in r2.items()})
        for nuis in ("linear", "nonlinear")
    ]
    tex_r2 = covariate_r2_table(
        cells.assign(**r2, cf_y=0.2, att_mu2=0.15),
        pd.concat(learners),
        caption="R2",
        label="tab:r2",
    )
    assert "(2, 1, 2) & 0.500 & 0.600 & 0.200 & 0.200 & 0.320 & 0.150" in tex_r2
    assert "(2, 1, 3) & 0.500 & 0.600 & 0.200 &  &  & " in tex_r2
