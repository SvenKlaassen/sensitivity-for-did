"""Functional tests for stacked aggregation of cellwise bounds (aggregation.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from did_sensitivity.dgps import make_confounded_did_data
from did_sensitivity.sensitivity import (
    aggregated_bounds,
    cellwise_bounds,
    fit_cellwise,
    normalize_sensitivity,
    oracle_sensitivity_parameters,
)
from did_sensitivity.sensitivity.cellwise import _cell_key, _fit_did_multi

MU2 = 0.1
GAMMA = 2.5
SEED = 20260615
X_COLS = ("X1", "X2", "X3", "X4")


@pytest.fixture(scope="module")
def moderate():
    """A moderate confounded panel + oracle-calibrated per-cell sensitivity inputs."""
    df = make_confounded_did_data(
        n_obs=4000, dgp_type=1, mu2=MU2, gamma=GAMMA, time_type="float", seed=SEED
    )
    oracle = oracle_sensitivity_parameters(df, mu2=MU2, gamma=GAMMA)
    gt = [(float(r.g), float(r.t_pre), float(r.t_eval)) for r in oracle.itertuples()]
    sens = normalize_sensitivity(oracle, gt, r2_alpha_source="from_mu2")
    return df, sens


def test_convex_average_and_bias_stacking(moderate):
    """The aggregated moments are exact convex averages of the cellwise ones
    (eq. agg_second_moments) and the aggregated bias is the stacked cellwise bias
    (eq. rho_agg_cellwise) -- verified against an independent fit/aggregate. A
    single-cell event time reproduces the cellwise CIs."""
    df, sens = moderate
    res_agg = aggregated_bounds(
        df, sens, r2_alpha_source="from_mu2", aggregation="eventstudy", seed=SEED
    )
    res_cell = cellwise_bounds(df, sens, r2_alpha_source="from_mu2", seed=SEED)

    # Independent fit (same seed -> identical cross-fitted nuisances) to read the
    # aggregation weight matrix in gt_combinations order.
    dml = _fit_did_multi(df, X_COLS, "never_treated", SEED)
    agg = dml.aggregate("eventstudy")
    weights = np.asarray(agg.aggregation_weights, dtype=float)  # (n_agg, n_cells)
    keys = [_cell_key(gt) for gt in dml.gt_combinations]

    cell = res_cell.set_index(["g", "t_pre", "t_eval"])
    sens_idx = sens.set_index(["g", "t_pre", "t_eval"])
    sigma2 = np.array([cell.loc[k, "sigma2"] for k in keys])
    nu2_short = np.array([cell.loc[k, "att_nu2_short"] for k in keys])
    s_scale = np.array([cell.loc[k, "att_s_scale"] for k in keys])
    r2a = np.array([cell.loc[k, "att_r2_alpha"] for k in keys])
    r2_y = np.array([float(sens_idx.loc[k, "R2_y"]) for k in keys])
    rho = np.array([float(sens_idx.loc[k, "rho"]) for k in keys])

    # The aggregated point estimate is the self-aggregate of the cellwise thetas
    # and agrees with doubleml's aggregated coef up to its Hajek normalization.
    theta_k = np.array([cell.loc[k, "att_theta"] for k in keys])
    np.testing.assert_allclose(
        res_agg["att_theta"].to_numpy(), weights @ theta_k, rtol=1e-10
    )
    theta_dml = np.asarray(agg.aggregated_frameworks.thetas).flatten()
    np.testing.assert_allclose(res_agg["att_theta"].to_numpy(), theta_dml, atol=0.02)

    # eq:agg_second_moments -- convex averages, no cross-terms.
    np.testing.assert_allclose(
        res_agg["sigma2_agg"].to_numpy(), weights @ sigma2, rtol=1e-10
    )
    np.testing.assert_allclose(
        res_agg["att_nu2_agg"].to_numpy(), weights @ nu2_short, rtol=1e-10
    )

    # eq:rho_agg_cellwise -- the constructed rho_agg makes the aggregated bias the
    # magnitude of the weighted sum of signed cellwise biases.
    signed_bias = rho * np.sqrt(r2_y) * np.sqrt((1.0 - r2a) / r2a) * s_scale
    np.testing.assert_allclose(
        res_agg["att_bias"].to_numpy(), np.abs(weights @ signed_bias), rtol=1e-8
    )

    # Unit-level CIs: a single-cell event time reproduces the cellwise CIs.
    singles = [
        (a, np.flatnonzero(w)[0]) for a, w in enumerate(weights) if (w != 0).sum() == 1
    ]
    assert singles
    for a, k in singles:
        for col in ("att_std_ci_lower", "att_ci_lower", "att_ci_upper"):
            np.testing.assert_allclose(
                res_agg.loc[a, col], cell.loc[keys[k], col], rtol=1e-12
            )

    # Sanity: aggregated inputs stay in range; CIs bracket the bound endpoints.
    r2a_agg = res_agg["att_r2_alpha_agg"]
    assert (r2a_agg > 0).all() and (r2a_agg <= 1).all()
    assert res_agg["att_rho_agg"].between(-1.0, 1.0).all()
    assert (res_agg["att_ci_lower"] <= res_agg["att_theta_lower"] + 1e-12).all()
    assert (res_agg["att_ci_upper"] >= res_agg["att_theta_upper"] - 1e-12).all()


def test_sensitivity_ci_wider_than_standard(moderate):
    """Under confounding the stacked sensitivity CI is wider than doubleml's
    standard aggregated CI (averaged over event times, robust to MC noise)."""
    df, sens = moderate
    res = aggregated_bounds(
        df, sens, r2_alpha_source="from_mu2", aggregation="eventstudy", seed=SEED
    )
    sens_w = (res["att_ci_upper"] - res["att_ci_lower"]).mean()
    std_w = (res["att_std_ci_upper"] - res["att_std_ci_lower"]).mean()
    assert sens_w > std_w + 1e-6, (sens_w, std_w)


def test_fit_cellwise_reaggregation(moderate):
    """One fit_cellwise reproduces both the cellwise frame and the aggregated frame
    (matching the standalone wrappers) and re-aggregates to another scheme without
    re-fitting; the group standard SE matches doubleml's aggregated SE."""
    df, sens = moderate
    result = fit_cellwise(df, sens, r2_alpha_source="from_mu2", seed=SEED)

    # .bounds == cellwise_bounds; .aggregate == aggregated_bounds (same single fit).
    pd.testing.assert_frame_equal(
        result.bounds, cellwise_bounds(df, sens, r2_alpha_source="from_mu2", seed=SEED)
    )
    pd.testing.assert_frame_equal(
        result.aggregate("eventstudy"),
        aggregated_bounds(
            df, sens, r2_alpha_source="from_mu2", aggregation="eventstudy", seed=SEED
        ),
    )

    # Re-aggregate the same object to a different scheme -- no re-fit needed.
    grp = result.aggregate("group")
    assert len(grp) > 0
    # Fixed group weights: the unit-level standard SE matches doubleml's aggregated
    # SE up to its Hajek normalization (both sum unit-level scores across cells).
    agg = result._dml_did.aggregate("group")
    se = (grp["att_theta"] - grp["att_std_ci_lower"]).to_numpy() / norm.ppf(0.90)
    se_dml = np.asarray(agg.aggregated_frameworks.all_ses).ravel()
    np.testing.assert_allclose(se, se_dml, rtol=0.03)
    pd.testing.assert_frame_equal(
        grp,
        aggregated_bounds(
            df, sens, r2_alpha_source="from_mu2", aggregation="group", seed=SEED
        ),
    )


def test_estimand_generalization_aggregated(moderate):
    """For estimand='ATE' the aggregated point estimate is the self-aggregate
    ``sum_k w_k theta_k`` of the cellwise ATE estimates, the sensitivity CI is
    wider than the standard CI under confounding, and fit_cellwise re-aggregation
    matches the standalone wrapper."""
    df, sens = moderate
    result = fit_cellwise(
        df, sens, r2_alpha_source="from_mu2", seed=SEED, estimand="ATE"
    )
    res = result.aggregate("eventstudy")

    # Self-aggregation identity against the independent weight matrix.
    dml = _fit_did_multi(df, X_COLS, "never_treated", SEED)
    weights = np.asarray(dml.aggregate("eventstudy").aggregation_weights, dtype=float)
    keys = [_cell_key(gt) for gt in dml.gt_combinations]
    cell = result.bounds.set_index(["g", "t_pre", "t_eval"])
    theta_k = np.array([cell.loc[k, "ate_theta"] for k in keys])
    np.testing.assert_allclose(
        res["ate_theta"].to_numpy(), weights @ theta_k, rtol=1e-10
    )

    pd.testing.assert_frame_equal(
        res,
        aggregated_bounds(
            df,
            sens,
            r2_alpha_source="from_mu2",
            aggregation="eventstudy",
            seed=SEED,
            estimand="ATE",
        ),
    )
    sens_w = (res["ate_ci_upper"] - res["ate_ci_lower"]).mean()
    std_w = (res["ate_std_ci_upper"] - res["ate_std_ci_lower"]).mean()
    assert sens_w > std_w + 1e-6, (sens_w, std_w)


def test_determinism_and_validation():
    """Same seed -> identical frame; the strict input contract is reused."""
    df = make_confounded_did_data(
        n_obs=800, dgp_type=1, mu2=MU2, gamma=GAMMA, time_type="float", seed=SEED
    )
    oracle = oracle_sensitivity_parameters(df, mu2=MU2, gamma=GAMMA)
    gt = [(float(r.g), float(r.t_pre), float(r.t_eval)) for r in oracle.itertuples()]
    sens = normalize_sensitivity(oracle, gt, r2_alpha_source="from_mu2")

    a = aggregated_bounds(df, sens, r2_alpha_source="from_mu2", seed=SEED)
    b = aggregated_bounds(df, sens, r2_alpha_source="from_mu2", seed=SEED)
    pd.testing.assert_frame_equal(a, b)

    bad = sens.copy()
    bad.loc[0, "rho"] = 5.0
    with pytest.raises(ValueError, match="rho"):
        aggregated_bounds(df, bad, r2_alpha_source="from_mu2", seed=SEED)


def test_common_support(moderate):
    """The counts match the cross-fitted scores outside each cell's limits."""
    from did_sensitivity.application import common_support, extract_cell_diagnostics

    df, sens = moderate
    dml = fit_cellwise(df, sens, r2_alpha_source="from_mu2", seed=SEED)._dml_did
    diags = [extract_cell_diagnostics(dml, k) for k in range(len(dml.gt_combinations))]
    support = common_support(diags, dml.gt_combinations)

    assert len(support) == len(dml.gt_combinations)
    assert (support["n_treated_above"] + support["n_control_below"]).sum() > 0
    for (_, row), diag in zip(support.iterrows(), diags, strict=True):
        d, m_hat = diag["d"].astype(bool), diag["m_hat"]
        inside = (m_hat >= row["lo"]) & (m_hat <= row["hi"])
        assert (d & (m_hat > row["hi"])).sum() == row["n_treated_above"]
        assert (~d & (m_hat < row["lo"])).sum() == row["n_control_below"]
        assert (d & (m_hat > 0.9)).sum() == row["n_treated_near_one"]
        outside = row["n_treated_above"] + row["n_control_below"]
        assert (~inside).sum() == outside
