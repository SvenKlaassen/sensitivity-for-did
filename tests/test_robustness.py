"""Functional tests for robustness values RV_mu/RVa_mu (sensitivity/robustness.py)."""

from __future__ import annotations

import pytest

from did_sensitivity.dgps import make_confounded_did_data
from did_sensitivity.sensitivity import (
    WEAK_OVERLAP_THRESHOLD,
    aggregated_robustness_values,
    robustness_values,
)
from did_sensitivity.sensitivity.cellwise import (
    _cell_key,
    _extract_cell_predictions,
    _fit_did_multi,
)

MU2 = 0.1
GAMMA = 2.5
SEED = 20260615
X_COLS = ("X1", "X2", "X3", "X4")


@pytest.fixture(scope="module")
def fitted():
    """A moderate confounded panel, fitted once, with its per-cell predictions."""
    df = make_confounded_did_data(
        n_obs=4000, dgp_type=1, mu2=MU2, gamma=GAMMA, time_type="float", seed=SEED
    )
    dml = _fit_did_multi(df, X_COLS, "never_treated", SEED)
    gt = list(dml.gt_combinations)
    cell_diagnostics = [_extract_cell_predictions(dml, k) for k in range(len(gt))]
    return dml, gt, cell_diagnostics


def test_robustness_values_cellwise(fitted):
    """RV_mu/RVa_mu land in-domain, RVa_mu <= RV_mu (the CI bound is always
    farther from theta_s than the point bound), and the returned RV_mu is a
    genuine root -- re-evaluating the point bound there lands at the null."""
    _, gt, cell_diagnostics = fitted
    res = robustness_values(
        cell_diagnostics, gt, estimand="ATT", rho=1.0, level=0.90, H0=0.0
    )

    assert len(res) == len(gt)
    assert (res["rv_mu"] >= 0.0).all()
    assert (res["rv_mu"] <= WEAK_OVERLAP_THRESHOLD).all()
    assert (res["rva_mu"] >= 0.0).all()
    assert (res["rva_mu"] <= res["rv_mu"] + 1e-9).all(), res[["rv_mu", "rva_mu"]]

    # Cross-check one cell against a direct re-evaluation at the reported rv_mu:
    # the point bound endpoint facing the null should sit at ~0 there (unless it
    # saturated at the WEAK_OVERLAP_THRESHOLD ceiling, i.e. no in-domain root).
    from did_sensitivity.sensitivity.robustness import _bound_at_x

    row = res.iloc[0]
    diag = cell_diagnostics[0]
    if row["rv_mu"] < WEAK_OVERLAP_THRESHOLD - 1e-6:
        bound_row = _bound_at_x(
            diag["y"],
            diag["d"],
            diag["m_hat"],
            diag["g_hat0"],
            diag["g_hat1"],
            _cell_key(gt[0]),
            row["rv_mu"],
            estimand="ATT",
            rho=1.0,
            level=0.90,
        )
        side = "theta_lower" if row["theta"] > 0.0 else "theta_upper"
        assert abs(bound_row[side]) < 1e-6, (row["rv_mu"], bound_row[side])


def test_aggregated_robustness_values(fitted):
    """RVa_mu,agg <= RV_mu,agg for every aggregation unit, and the reported
    RV_mu,agg is a genuine root of the aggregated point bound."""
    dml, gt, cell_diagnostics = fitted
    res = aggregated_robustness_values(
        cell_diagnostics,
        gt,
        dml,
        aggregation="eventstudy",
        estimand="ATT",
        rho=1.0,
        level=0.90,
        H0=0.0,
    )

    assert len(res) > 0
    assert (res["rv_mu_agg"] >= 0.0).all()
    assert (res["rv_mu_agg"] <= WEAK_OVERLAP_THRESHOLD).all()
    assert (res["rva_mu_agg"] <= res["rv_mu_agg"] + 1e-9).all(), res[
        ["rv_mu_agg", "rva_mu_agg"]
    ]

    from did_sensitivity.sensitivity.aggregation import _assemble_aggregated
    from did_sensitivity.sensitivity.cellwise import _unit_cohorts, estimand_cell

    row = res.iloc[0]
    if row["rv_mu_agg"] < WEAK_OVERLAP_THRESHOLD - 1e-6:
        x = float(row["rv_mu_agg"])
        cells = []
        for diag, gtk in zip(cell_diagnostics, gt, strict=True):
            cell = estimand_cell(
                diag["y"],
                diag["d"],
                diag["m_hat"],
                diag["g_hat0"],
                diag["g_hat1"],
                estimand="ATT",
                r2_y=x,
                rho=1.0,
                mu2=x,
            )
            cell["key"] = _cell_key(gtk)
            cell["unit_idx"] = diag["unit_idx"]
            cells.append(cell)
        agg_frame = _assemble_aggregated(
            cells,
            dml,
            unit_cohort=_unit_cohorts(dml),
            aggregation="eventstudy",
            level=0.90,
            r2_alpha_source="from_mu2",
        ).set_index("aggregation")
        side = "theta_lower" if row["theta"] > 0.0 else "theta_upper"
        assert abs(agg_frame.loc[row["aggregation"], side]) < 1e-6


def test_implied_values(fitted):
    """The implied value is the x at which the bias bound equals the distance
    between the estimate and ``H0``. A small distance needs the delta floor off."""
    dml, gt, cell_diagnostics = fitted
    theta = robustness_values(cell_diagnostics, gt, rho=1.0)["theta"].to_numpy()
    gap = 0.02
    opts = {"rho": 1.0, "floor_positive_delta": False}
    res = robustness_values(cell_diagnostics, gt, H0=theta - gap, **opts)

    from did_sensitivity.sensitivity.robustness import _bound_at_x

    diag, row = cell_diagnostics[0], res.iloc[0]
    preds = [diag[k] for k in ("y", "d", "m_hat", "g_hat0", "g_hat1")]
    bound = _bound_at_x(
        *preds, _cell_key(gt[0]), row["rv_mu"], estimand="ATT", level=0.90, **opts
    )
    assert bound["bias"] == pytest.approx(gap, abs=1e-6)
    floored = robustness_values(cell_diagnostics, gt, H0=theta - gap, rho=1.0)
    assert (floored["rv_mu"] <= res["rv_mu"] + 1e-9).all()

    agg = aggregated_robustness_values(cell_diagnostics, gt, dml, rho=1.0)
    agg_implied = aggregated_robustness_values(
        cell_diagnostics, gt, dml, H0=agg["theta"].to_numpy() - gap, **opts
    )
    assert (agg_implied["rv_mu_agg"] > 0.0).all()
    assert (agg_implied["rv_mu_agg"] < agg["rv_mu_agg"]).all()
