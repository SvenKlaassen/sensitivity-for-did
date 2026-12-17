"""Functional test of the outcome-difference R2 diagnostics on synthetic cells."""

from types import SimpleNamespace

import numpy as np
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from did_sensitivity.application import (
    mz_r2_without_covariate,
    nuisance_performance_comparison_table,
    nuisance_performance_table,
    outcome_difference_r2_by_aggregate,
    outcome_difference_r2_eventtime_table,
    summarize_nuisance_performance,
)


def _cell(rng, n=4_000, effect=1.0, slope=1.0, ps_slope=0.0):
    x = rng.normal(size=n)
    # probit index Phi^{-1}(0.4) + ps_slope * w, so Var(index) = ps_slope^2; w is
    # independent of x, so the outcome-side population values do not change.
    w = rng.normal(size=n)
    m_hat = norm.cdf(norm.ppf(0.4) + ps_slope * w)
    d = rng.binomial(1, m_hat).astype(float)
    y = effect * d + slope * x + rng.normal(size=n)
    g = effect * np.c_[np.zeros(n), np.ones(n)] + (slope * x)[:, None]
    folds = np.array_split(rng.permutation(n), 5)
    smpls = [(np.setdiff1d(np.arange(n), test), test) for test in folds]
    return {
        "smpls": smpls,
        "x": np.c_[x, w],
        "y": y,
        "d": d,
        "m_hat": m_hat,
        "g_hat0": g[:, 0],
        "g_hat1": g[:, 1],
    }


def test_outcome_difference_r2_matches_population_values():
    rng = np.random.default_rng(0)
    cells = [_cell(rng), _cell(rng, slope=2.0, ps_slope=1.0)]
    table = nuisance_performance_table(cells, [(2.0, 1.0, 2.0), (3.0, 2.0, 3.0)])

    # McKelvey--Zavoina R2 = Var(index) / (Var(index) + 1), estimated by the
    # probit recalibration: 0 for a constant propensity, 1/2 for a correctly
    # specified probit index with unit variance.
    assert table["mz_r2_m"].iloc[0] == 0.0
    assert abs(table["mz_r2_m"].iloc[1] - 0.5) < 0.03
    # Refitted without the irrelevant x, the value stays; without w, it vanishes.
    assert abs(mz_r2_without_covariate(cells, LogisticRegression(), 0)[1] - 0.5) < 0.03
    assert mz_r2_without_covariate(cells, LogisticRegression(), 1)[1] < 0.01

    # Var(ΔY) = 0.24 + slope^2 + 1, R2_D = 0.24 / Var(ΔY),
    # partial R2_{X|D} = slope^2 / (slope^2 + 1).
    for row, slope in zip(table.itertuples(), (1.0, 2.0), strict=True):
        var = 0.24 + slope**2 + 1.0
        assert abs(row.r2_dy_d - 0.24 / var) < 0.03
        assert abs(row.r2_dy_dx - (0.24 + slope**2) / var) < 0.03
        assert abs(row.partial_r2_dy_x_d - slope**2 / (slope**2 + 1.0)) < 0.03

    # Predictions worse than the cell mean and the cohort share yield zero.
    worse = cells[1] | {
        "g_hat0": -cells[1]["g_hat0"],
        "g_hat1": -cells[1]["g_hat1"],
        "m_hat": 1.0 - cells[1]["m_hat"],
    }
    capped = nuisance_performance_table([worse], [(3.0, 2.0, 3.0)]).iloc[0]
    assert (capped[["r2_dy_dx", "partial_r2_dy_x_d", "pseudo_r2_m"]] == 0.0).all()

    summary = summarize_nuisance_performance(table, cell_weights=np.array([1.0, 0.0]))
    assert summary["partial_r2_dy_x_d_weighted"] == table["partial_r2_dy_x_d"].iloc[0]
    assert summary["partial_r2_dy_x_d_mean"] == table["partial_r2_dy_x_d"].mean()
    assert 0.5 < summary["partial_r2_dy_x_d_pooled"] < 0.8

    summaries = {"Oracle": summary}
    comparison = nuisance_performance_comparison_table(
        summaries, caption="c", label="l"
    )
    assert "Oracle" in comparison
    r2_only = nuisance_performance_comparison_table(
        summaries, caption="c", label="l", r2_only=True
    )
    assert "Norm. RMSE" not in r2_only and "McKelvey--Zavoina" in r2_only
    assert summary["ml_m_mz_r2"] == table["mz_r2_m"].mean()

    # Two event times, one cell each: per-event-time values equal the cell values.
    agg = SimpleNamespace(
        aggregation_weights=np.eye(2), aggregation_names=["0.0", "1.0"]
    )
    by_e = outcome_difference_r2_by_aggregate(
        table, SimpleNamespace(aggregate=lambda _: agg)
    )
    assert list(by_e["aggregation"]) == [0, 1]
    for scheme in ("weighted", "pooled", "mean"):
        np.testing.assert_allclose(
            by_e[f"partial_r2_dy_x_d_{scheme}"], table["partial_r2_dy_x_d"]
        )
    tex = outcome_difference_r2_eventtime_table(
        {"Oracle": by_e}, caption="c", label="l"
    )
    assert "Panel C" in tex
