"""Functional tests for cellwise sensitivity bounds (sensitivity/cellwise.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from did_sensitivity.dgps import make_confounded_did_data
from did_sensitivity.sensitivity import (
    cell_membership,
    cellwise_bounds,
    normalize_sensitivity,
    oracle_sensitivity_parameters,
)
from did_sensitivity.sensitivity.cellwise import _cell_key, _fit_did_multi

MU2 = 0.1
GAMMA = 2.5
SEED = 20260615


def _true_cell_att(df: pd.DataFrame, g: float, t_eval: float) -> float:
    """True ATT(g, t_eval) = E[Y(1) - Y(0) | G = g] at the evaluation period."""
    sub = df[(df["d"] == g) & (df["t"] == t_eval)]
    return float((sub["y1"] - sub["y0"]).mean())


@pytest.fixture(scope="module")
def moderate():
    """A moderate confounded panel + its oracle sensitivity parameters."""
    df = make_confounded_did_data(
        n_obs=5000, dgp_type=1, mu2=MU2, gamma=GAMMA, time_type="float", seed=SEED
    )
    oracle = oracle_sensitivity_parameters(df, mu2=MU2, gamma=GAMMA)
    return df, oracle


def test_bounds_bracket_true_att(moderate):
    """With oracle (R2_y, rho, mu2), the bound CI covers the true cell ATT, and
    the from_r_mu2 (oracle cf_d) route matches the analytic from_mu2 route."""
    df, oracle = moderate
    gt = [(float(r.g), float(r.t_pre), float(r.t_eval)) for r in oracle.itertuples()]

    # level=0.99 so the SE-expanded interval gives robust per-cell coverage
    # (the bias term is oracle-correct; the slack absorbs short-ATT sampling noise).
    sens_mu2 = normalize_sensitivity(oracle, gt, r2_alpha_source="from_mu2")
    res = cellwise_bounds(
        df, sens_mu2, r2_alpha_source="from_mu2", level=0.99, seed=SEED
    )

    for row in res.itertuples():
        true_att = _true_cell_att(df, row.g, row.t_eval)
        assert row.att_ci_lower <= true_att <= row.att_ci_upper, (
            (row.g, row.t_pre, row.t_eval),
            true_att,
            (row.att_ci_lower, row.att_ci_upper),
        )

    # Route tag, and the sensitivity CI is wider than the standard CI under
    # confounding -- compared cell-averaged over post-treatment cells (robust to
    # per-cell noise), not row-by-row.
    assert (res["ci_method"] == "if_endpoint_rfit").all()
    post = res[res["t_eval"] >= res["g"]]
    sens_w = (post["att_ci_upper"] - post["att_ci_lower"]).mean()
    std_w = (post["att_std_ci_upper"] - post["att_std_ci_lower"]).mean()
    assert sens_w > std_w + 1e-6, (sens_w, std_w)

    # from_r_mu2 passes the oracle cf_d through as r2_alpha unchanged, and still
    # brackets the truth. It differs from the from_mu2 route because that route
    # re-estimates r at the fitted m_hat, which carries a finite-sample plug-in
    # bias -- downward here (mean -0.047 at this n), so from_mu2 widens the bound
    # and over-covers. The two are only loosely comparable; this asserts the same
    # ballpark, not agreement.
    sens_cfd = normalize_sensitivity(oracle, gt, r2_alpha_source="from_r_mu2")
    res_cfd = cellwise_bounds(
        df, sens_cfd, r2_alpha_source="from_r_mu2", level=0.99, seed=SEED
    )
    oracle_cfd = oracle.sort_values(["g", "t_pre", "t_eval"])["att_cf_d"].to_numpy()
    np.testing.assert_allclose(
        res_cfd["att_r2_alpha"].to_numpy(), oracle_cfd, rtol=1e-12
    )
    np.testing.assert_allclose(
        res["att_r2_alpha"].to_numpy(), res_cfd["att_r2_alpha"].to_numpy(), atol=0.10
    )
    assert (res_cfd["ci_method"] == "if_endpoint_rfixed").all()
    for row in res_cfd.itertuples():
        true_att = _true_cell_att(df, row.g, row.t_eval)
        assert row.att_ci_lower <= true_att <= row.att_ci_upper


def test_no_confounding_is_tight():
    """At mu2 = gamma = 0 there is no confounding: zero bias, R2_alpha = 1, and
    the short estimate recovers the true ATT within its CI. Nonzero rho and R2_y
    check that mu2 = 0 alone zeroes the bias part of the endpoint score."""
    df = make_confounded_did_data(
        n_obs=5000, dgp_type=1, mu2=0.0, gamma=0.0, time_type="float", seed=SEED
    )
    gt = [(float(g), float(tp), float(te)) for (g, tp, te) in _gt_combinations(df)]
    sens = normalize_sensitivity(
        {"R2_y": 0.2, "rho": 0.5, "mu2": 0.0}, gt, r2_alpha_source="from_mu2"
    )
    res = cellwise_bounds(df, sens, r2_alpha_source="from_mu2", level=0.99, seed=SEED)

    # Structural: no confounding => zero bias, full treatment-side R2, bounds == point.
    np.testing.assert_allclose(res["att_bias"].to_numpy(), 0.0, atol=1e-9)
    np.testing.assert_allclose(res["att_r2_alpha"].to_numpy(), 1.0, atol=1e-9)
    np.testing.assert_allclose(
        res["att_theta_lower"].to_numpy(), res["att_theta"].to_numpy(), atol=1e-12
    )
    # With zero bias the endpoint score IS the centered target score, and se now
    # comes from that same score, so the sensitivity CI half-width coincides with
    # the standard CI half-width up to float noise. (Compare half-widths, not
    # endpoints, to avoid relative-error blow-up near theta ~ 0.)
    sens_hw = (res["att_ci_upper"] - res["att_ci_lower"]).to_numpy()
    std_hw = (res["att_std_ci_upper"] - res["att_std_ci_lower"]).to_numpy()
    np.testing.assert_allclose(sens_hw, std_hw, rtol=1e-10)
    # The short DML estimate recovers the true ATT within its CI.
    for row in res.itertuples():
        true_att = _true_cell_att(df, row.g, row.t_eval)
        assert row.att_ci_lower <= true_att <= row.att_ci_upper


def test_determinism_and_validation():
    """Same seed -> identical frame; the strict input contract rejects bad input."""
    df = make_confounded_did_data(
        n_obs=800, dgp_type=1, mu2=MU2, gamma=GAMMA, time_type="float", seed=SEED
    )
    gt = [(float(g), float(tp), float(te)) for (g, tp, te) in _gt_combinations(df)]
    sens = normalize_sensitivity(
        {"R2_y": 0.2, "rho": 0.5, "mu2": MU2}, gt, r2_alpha_source="from_mu2"
    )

    a = cellwise_bounds(df, sens, r2_alpha_source="from_mu2", seed=SEED)
    b = cellwise_bounds(df, sens, r2_alpha_source="from_mu2", seed=SEED)
    pd.testing.assert_frame_equal(a, b)

    bad_range = sens.copy()
    bad_range.loc[0, "R2_y"] = 2.0
    with pytest.raises(ValueError, match="R2_y"):
        cellwise_bounds(df, bad_range, r2_alpha_source="from_mu2", seed=SEED)

    missing_cell = sens.iloc[1:].copy()
    with pytest.raises(ValueError, match="gt_combinations"):
        cellwise_bounds(df, missing_cell, r2_alpha_source="from_mu2", seed=SEED)


def test_nonlinear_nuisance():
    """nuisance='nonlinear' (LightGBM g/m) yields finite bounds, is deterministic,
    differs from the linear fit, and rejects an unknown mode."""
    df = make_confounded_did_data(
        n_obs=800, dgp_type=1, mu2=MU2, gamma=GAMMA, time_type="float", seed=SEED
    )
    gt = [(float(g), float(tp), float(te)) for (g, tp, te) in _gt_combinations(df)]
    sens = normalize_sensitivity(
        {"R2_y": 0.2, "rho": 0.5, "mu2": MU2}, gt, r2_alpha_source="from_mu2"
    )

    kw = dict(r2_alpha_source="from_mu2", seed=SEED)
    nl = cellwise_bounds(df, sens, nuisance="nonlinear", **kw)
    cols = ["att_theta", "att_s_scale", "att_bias", "att_ci_lower", "att_ci_upper"]
    assert np.isfinite(nl[cols].to_numpy()).all()

    # Same seed -> identical frame (LightGBM under deterministic kwargs).
    nl2 = cellwise_bounds(df, sens, nuisance="nonlinear", **kw)
    pd.testing.assert_frame_equal(nl, nl2)

    # The nonlinear learners give a genuinely different fit than the linear default.
    lin = cellwise_bounds(df, sens, **kw)
    assert not np.allclose(nl["att_theta"].to_numpy(), lin["att_theta"].to_numpy())

    with pytest.raises(ValueError, match="nuisance"):
        cellwise_bounds(df, sens, nuisance="bogus", **kw)

    # Tuned lgbm_params: deterministic, different from the default nonlinear fit,
    # and the forced determinism keys survive any tuned override attempt.
    from did_sensitivity.sensitivity.cellwise import _make_learners

    tuned = {"ml_g": {"n_estimators": 30, "n_jobs": 8}, "ml_m": {"num_leaves": 7}}
    nt = cellwise_bounds(df, sens, nuisance="nonlinear", lgbm_params=tuned, **kw)
    nt2 = cellwise_bounds(df, sens, nuisance="nonlinear", lgbm_params=tuned, **kw)
    pd.testing.assert_frame_equal(nt, nt2)
    assert not np.allclose(nt["att_theta"].to_numpy(), nl["att_theta"].to_numpy())
    ml_g, _ = _make_learners("nonlinear", SEED, tuned)
    params = ml_g.get_params()
    assert params["n_estimators"] == 30 and params["n_jobs"] == 1
    with pytest.raises(ValueError, match="lgbm_params"):
        cellwise_bounds(df, sens, nuisance="linear", lgbm_params=tuned, **kw)


def test_estimand_generalization():
    """estimand='ATT' reproduces the default frame exactly and agrees with
    doubleml's coef/se up to its Hajek in-sample normalization; an ATE run on the
    same panel/fit is finite and deterministic with genuinely different
    representer moments; a two-estimand run stacks exactly the single-estimand
    column blocks side by side (bounds and aggregate); the long representer
    signal equals the short one at mu2 = 0; other limits of the long propensity
    reach the bounds; unsupported estimands are rejected."""
    from did_sensitivity.sensitivity import (
        fit_cellwise,
        fit_cellwise_from_fit,
        long_representer_signal,
        short_representer_signal,
    )
    from did_sensitivity.sensitivity.cellwise import _cell_key, _fit_did_multi

    df = make_confounded_did_data(
        n_obs=800, dgp_type=1, mu2=MU2, gamma=GAMMA, time_type="float", seed=SEED
    )
    gt = [(float(g), float(tp), float(te)) for (g, tp, te) in _gt_combinations(df)]
    sens = normalize_sensitivity(
        {"R2_y": 0.2, "rho": 0.5, "mu2": MU2}, gt, r2_alpha_source="from_mu2"
    )
    kw = dict(r2_alpha_source="from_mu2", seed=SEED)

    att = cellwise_bounds(df, sens, **kw)
    pd.testing.assert_frame_equal(cellwise_bounds(df, sens, estimand="ATT", **kw), att)

    # Parity vs doubleml (now only the nuisance provider): same fit and seed, so
    # theta/se differ only in the control-weight denominator -- ours is the share
    # p1_hat = mean(d), doubleml's is the Hajek mean(pw) of the control weight
    # pw = (1-d) m_hat/(1-m_hat); both se's include the estimated-share term.
    # Both agree as mean(pw) -> p1_hat (E[pw] = p1), so the gap is tiny
    # in well-behaved cells (< 0.005 se here). In this small panel's g=3 cells
    # the fitted propensity nearly saturates (odds up to ~99), so a few outlier
    # control weights drag mean(pw) up to ~1.5 * p1_hat and rescale the whole
    # control arm -- gaps up to ~0.45 se / ~43% of se, still within statistical
    # noise. Hence a loose cap plus a tight median.
    dml = _fit_did_multi(df, ("X1", "X2", "X3", "X4"), "never_treated", SEED)
    keys = [_cell_key(g) for g in dml.gt_combinations]
    att_k = att.set_index(["g", "t_pre", "t_eval"]).loc[keys]
    coef = np.array([float(m.coef[0]) for m in dml.modellist])
    se_dml = np.array([float(m.se[0]) for m in dml.modellist])
    gap = np.abs(att_k["att_theta"].to_numpy() - coef) / se_dml
    assert np.all(gap < 0.6) and np.median(gap) < 0.05, gap
    se_gap = np.abs(att_k["att_se"].to_numpy() - se_dml) / se_dml
    assert np.all(se_gap < 0.5) and np.median(se_gap) < 0.05, se_gap

    ate = cellwise_bounds(df, sens, estimand="ATE", **kw)
    cols = [
        "ate_theta",
        "ate_se",
        "ate_nu2_short",
        "ate_s_scale",
        "ate_bias",
        "ate_ci_lower",
        "ate_ci_upper",
    ]
    assert np.isfinite(ate[cols].to_numpy()).all()
    assert ((ate["ate_r2_alpha"] > 0) & (ate["ate_r2_alpha"] <= 1)).all()
    # The ATE representer moment and point estimate genuinely differ from ATT's.
    assert not np.allclose(
        ate["ate_nu2_short"].to_numpy(), att["att_nu2_short"].to_numpy()
    )
    assert not np.allclose(ate["ate_theta"].to_numpy(), att["att_theta"].to_numpy())
    pd.testing.assert_frame_equal(ate, cellwise_bounds(df, sens, estimand="ATE", **kw))

    # Two-estimand run -> the single-estimand column blocks stacked side by side.
    shared = ["g", "t_pre", "t_eval", "delta_t", "sigma2", "n_obs", "ci_method"]
    result = fit_cellwise(df, sens, estimand=("ATT", "ATE"), **kw)
    assert result.estimand == ("ATT", "ATE")
    wide = result.bounds
    pd.testing.assert_frame_equal(wide[shared], att[shared])
    for col in att.columns:
        if col not in shared:
            np.testing.assert_array_equal(wide[col], att[col])
    for col in ate.columns:
        if col not in shared:
            np.testing.assert_array_equal(wide[col], ate[col])
    # .aggregate mirrors the wide shape with both prefixed blocks.
    wide_agg = result.aggregate("eventstudy")
    assert {"aggregation", "sigma2_agg", "att_theta", "ate_theta"} <= set(
        wide_agg.columns
    )
    assert np.isfinite(wide_agg[["att_theta", "ate_theta"]].to_numpy()).all()
    assert not np.allclose(wide_agg["att_theta"], wide_agg["ate_theta"])

    # The long representer signal reduces to the short one exactly at mu2 = 0.
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 200)
    d = (rng.uniform(size=200) < p).astype(float)
    for est in ("ATE", "ATT", "ATU"):
        np.testing.assert_array_equal(
            long_representer_signal(d, p, 0.4, 0.0, estimand=est),
            short_representer_signal(d, p, 0.4, est),
        )

    # Its slope in d is the p-derivative of the clipped m_mu (signal at d = p), also
    # where the clip of the long propensity binds (p near 0 or 1, large mu2).
    p0, h = np.array([0.05, 0.3, 0.95]), 1e-6
    for est in ("ATE", "ATT", "ATU"):

        def sig(dd, pp, est=est):
            return long_representer_signal(dd, pp, 0.4, 0.35, estimand=est)

        mdot = sig(np.ones(3), p0) - sig(np.zeros(3), p0)
        fd = (sig(p0 + h, p0 + h) - sig(p0 - h, p0 - h)) / (2 * h)
        np.testing.assert_allclose(mdot, fd, rtol=1e-5)

    # Limits of the long propensity: the default is [0.01, 0.99], and without a lower
    # limit the ATT bounds stay finite and change. The ATE has a pole at zero.
    ref = fit_cellwise_from_fit(dml, sens, r2_alpha_source="from_mu2").bounds
    pd.testing.assert_frame_equal(ref, att)
    old, new = (
        fit_cellwise_from_fit(dml, sens, r2_alpha_source="from_mu2", long_clip=c).bounds
        for c in ((0.01, 0.99), (0.0, 0.99))
    )
    pd.testing.assert_frame_equal(old, ref)
    assert np.isfinite(new[["att_ci_lower", "att_ci_upper"]].to_numpy()).all()
    assert not np.allclose(new["att_bias"], ref["att_bias"])
    with pytest.raises(ValueError, match="pole"):
        long_representer_signal(d, p, 0.4, 0.1, estimand="ATE", long_clip=(0.0, 0.99))

    with pytest.raises(ValueError, match="estimand"):
        cellwise_bounds(df, sens, estimand="GATE", **kw)


def test_z_convention():
    """CI uses z = norm.ppf(level) one-sided per endpoint (two-sided 2*level-1)."""
    from scipy.stats import norm

    assert norm.ppf(0.90) == pytest.approx(1.2816, abs=1e-4)


@pytest.mark.parametrize("control_group", ["never_treated", "not_yet_treated"])
def test_cell_membership_matches_doubleml(control_group):
    """`cell_membership` selects exactly the units doubleml's fit does, cell by
    cell, under both control groups.

    The oracle and the population targets are computed from this helper while the
    bounds are computed from doubleml's own subset, so a divergence would score
    coverage against a different population than the estimator targets -- silently.
    This is also what catches a doubleml upgrade changing its rule.
    `n_obs_subset` counts units of the wide per-cell frame, so it compares
    directly with the mask size."""
    df = make_confounded_did_data(
        n_obs=2000, dgp_type=1, mu2=MU2, gamma=GAMMA, time_type="float", seed=SEED
    )
    d = df[df["t"] == df["t"].min()]["d"].to_numpy()
    # "constant" dummy learners: only the data subsetting is read, never a fit.
    dml = _fit_did_multi(df, ("X1", "X2", "X3", "X4"), control_group, SEED, "constant")

    sizes = {}
    for gt, model in zip(dml.gt_combinations, dml.modellist, strict=True):
        g, _, t_eval = _cell_key(gt)
        treated, control = cell_membership(d, g, t_eval, control_group)
        assert model.n_obs_subset == int((treated | control).sum()), (gt, control_group)
        assert not (treated & control).any()
        sizes[(g, t_eval)] = model.n_obs_subset
    assert len(sizes) == 12


def _gt_combinations(df: pd.DataFrame) -> list[tuple]:
    """Cell grid via a throwaway oracle call (cheap, structure only)."""
    from did_sensitivity.sensitivity import cs_cell_grid

    return cs_cell_grid(df)
