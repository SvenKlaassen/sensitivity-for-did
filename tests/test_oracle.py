"""Functional tests for the analytic oracle (sensitivity/oracle.py).

Every nuisance is a closed form, so the parameters are exact given the draw and
only carry Monte Carlo error.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from did_sensitivity.dgps import make_confounded_did_data
from did_sensitivity.sensitivity import (
    latent_index_r2,
    mckelvey_zavoina_r2,
    normalize_sensitivity,
    oracle_sensitivity_parameters,
)
from did_sensitivity.sensitivity.oracle import (
    _expected_confounder_given_group,
    _group_columns,
)

MU2 = 0.1
GAMMA = 2.5
N_OBS = 25_000
ESTIMANDS = ("ATE", "ATT", "ATU")


@pytest.fixture(scope="module")
def panel():
    return make_confounded_did_data(
        n_obs=N_OBS, dgp_type=1, mu2=MU2, gamma=GAMMA, time_type="float", seed=20260611
    )


@pytest.fixture(scope="module")
def oracle(panel):
    return oracle_sensitivity_parameters(
        panel, estimand=ESTIMANDS, mu2=MU2, gamma=GAMMA
    ).set_index(["g", "t_pre", "t_eval"])


def test_parameters_and_short_propensity(panel, oracle):
    """Parameters are finite, in range and internally consistent, the reported
    mu2 recovers the DGP value, the probit step recovers the latent-index R2, and
    the short propensity is the *A-marginal* of the long multinomial.

    That last check is the load-bearing one: the DGP draws ``G | X, A`` from
    ``long_group_probabilities(p_group_short, ...)``, and that map does not
    preserve its input as the marginal. Building the short propensity from the
    exported ``p_group_short`` instead leaves ``E[alpha - alpha_s] != 0``, which
    breaks the projection condition the bias identity rests on -- and it does
    not show up in the mu2 recovery below, so it needs asserting directly.
    """
    assert np.all((oracle["cf_y"] >= 0.0) & (oracle["cf_y"] < 1.0))
    assert np.all(oracle["sigma2_s"] > 0.0)
    for e in ("ate", "att", "atu"):
        assert np.all((oracle[f"{e}_cf_d"] > 0.0) & (oracle[f"{e}_cf_d"] <= 1.0))
        assert np.allclose(
            oracle[f"{e}_cf_d"], oracle[f"{e}_nu2_s"] / oracle[f"{e}_nu2"]
        )
        assert abs(oracle[f"{e}_mu2"].median() - MU2) < 0.025

    r2 = oracle[["r2_y_dx", "r2_d_x", "mcfadden"]].to_numpy()
    assert np.all((r2 > 0.0) & (r2 < 1.0))
    # The strengths are the shares of the remaining variance that A explains.
    share_y = (oracle["r2_y_dxa"] - oracle["r2_y_dx"]) / (1 - oracle["r2_y_dx"])
    share_d = (oracle["r2_d_xa"] - oracle["r2_d_x"]) / (1 - oracle["r2_d_x"])
    assert np.allclose(share_y, oracle["cf_y"], atol=0.02)
    assert np.allclose(share_d, MU2, atol=0.02)
    # The probit step recovers the latent-index R2 and ignores pure noise.
    rng = np.random.default_rng(0)
    p = norm.cdf(rng.normal(scale=0.5, size=N_OBS))
    d = (rng.random(N_OBS) < p).astype(float)
    assert abs(latent_index_r2(d, p) - mckelvey_zavoina_r2(p)) < 0.02
    assert latent_index_r2(rng.permutation(d), p) < 0.002

    static = panel.groupby("id").first()
    p_group_short = static[_group_columns(panel)].to_numpy()
    _, p_short = _expected_confounder_given_group(p_group_short, MU2, "simultaneous")
    cohorts = np.sort(panel["d"].unique())
    realized = np.array([(static["d"].to_numpy() == c).mean() for c in cohorts])
    assert (
        np.abs(realized - p_short.mean(0)).max()
        < np.abs(realized - p_group_short.mean(0)).max()
    )


def test_estimand_blocks_and_selector(oracle):
    """The prefixed blocks genuinely differ across estimands (distinct
    representer moments), and normalize_sensitivity selects the requested
    block into the unprefixed downstream schema."""
    assert not np.allclose(oracle["ate_nu2_s"], oracle["att_nu2_s"])
    assert not np.allclose(oracle["atu_cf_d"], oracle["att_cf_d"])

    gt = list(oracle.index)
    src = oracle.reset_index()
    sens_att = normalize_sensitivity(src, gt, r2_alpha_source="from_mu2")
    sens_ate = normalize_sensitivity(
        src, gt, r2_alpha_source="from_mu2", estimand="ATE"
    )
    np.testing.assert_array_equal(sens_att["mu2"], oracle["att_mu2"].to_numpy())
    np.testing.assert_array_equal(sens_ate["mu2"], oracle["ate_mu2"].to_numpy())
    np.testing.assert_array_equal(sens_ate["rho"], oracle["ate_rho"].to_numpy())
    np.testing.assert_array_equal(sens_ate["R2_y"], oracle["cf_y"].to_numpy())


def test_sequential_assignment_oracle():
    """Sequential assignment runs through the oracle: every column is finite and
    in range under the survival-composition long propensity, and the reported
    mu2 is cohort-varying (earlier cohorts drift up above the last treated
    cohort, which tracks the DGP value)."""
    df = make_confounded_did_data(
        n_obs=N_OBS,
        dgp_type=1,
        mu2=MU2,
        gamma=GAMMA,
        time_type="float",
        assignment_method="sequential",
        seed=20260611,
    )
    res = oracle_sensitivity_parameters(
        df, estimand=ESTIMANDS, mu2=MU2, gamma=GAMMA, assignment_method="sequential"
    )

    assert np.all((res["cf_y"] >= 0.0) & (res["cf_y"] < 1.0))
    for e in ("ate", "att", "atu"):
        for key in ("cf_d", "rho", "mu2", "nu2_s", "nu2"):
            assert np.all(np.isfinite(res[f"{e}_{key}"]))
        assert np.all((res[f"{e}_mu2"] >= 0.0) & (res[f"{e}_mu2"] <= 0.476))

    # The reported mu2 is cohort-varying: the survival composition inflates the
    # earliest cohort's confounding strength above the last treated cohort's.
    cohorts = np.sort(res["g"].unique())
    for e in ("ate", "att", "atu"):
        by_cohort = res.groupby("g")[f"{e}_mu2"].median()
        assert by_cohort[cohorts[0]] > by_cohort[cohorts[-1]]
