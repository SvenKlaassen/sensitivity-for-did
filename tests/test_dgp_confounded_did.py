"""Tests for the confounded staggered-adoption DiD data-generating process."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from did_sensitivity.dgps import (
    expected_loading_amplitude,
    loading_basis,
    long_group_probabilities,
    make_confounded_did_data,
)
from did_sensitivity.dgps.dgp_confounded_did import (
    _assign_treatment_sequential,
    _assign_treatment_simultaneous,
    _quasi_gaussian_long_propensity_binary,
)

GAMMA = 2.5
SEED = 20260611


@pytest.fixture(scope="module")
def panel():
    return make_confounded_did_data(
        n_obs=2000,
        dgp_type=1,
        mu2=0.1,
        gamma=GAMMA,
        time_type="float",
        seed=SEED,
    )


def test_determinism(panel):
    """Same seed gives a byte-identical frame (determinism contract)."""
    rerun = make_confounded_did_data(
        n_obs=2000,
        dgp_type=1,
        mu2=0.1,
        gamma=GAMMA,
        time_type="float",
        seed=SEED,
    )
    pd.testing.assert_frame_equal(panel, rerun)


def test_loading_bound(panel):
    """|L_{i,t}| <= gamma exactly; amplitude columns respect their link ranges."""
    assert np.all(np.abs(panel["latent_loading"]) <= GAMMA)
    assert np.all((panel["loading_amp_1"] > 0.0) & (panel["loading_amp_1"] < 1.0))
    assert np.all(np.abs(panel["loading_amp_2"]) < 1.0)


def test_loading_structure(panel):
    """latent_loading == gamma * (amp @ loading_basis(u)) row by row."""
    t = panel["t"].to_numpy()
    basis = loading_basis(t / t.max())
    amps = panel[["loading_amp_1", "loading_amp_2"]].to_numpy()
    expected = GAMMA * np.einsum("nk,nk->n", amps, basis)
    np.testing.assert_allclose(panel["latent_loading"], expected, atol=1e-12)


def test_full_window_loading_gap_zero(panel):
    """The sinusoidal pair completes one period over the panel, so the loading
    gap between the first and last period vanishes (full-window cells only)."""
    first = panel[panel["t"] == panel["t"].min()].set_index("id")["latent_loading"]
    last = panel[panel["t"] == panel["t"].max()].set_index("id")["latent_loading"]
    np.testing.assert_allclose(first, last, atol=1e-12)
    # interior gaps are non-degenerate
    mid = panel[panel["t"] == 1.0].set_index("id")["latent_loading"]
    assert np.std(mid - first) > 0.1


def test_expected_loading_amplitude_matches_realized(panel):
    """The generic amplitude-noise quadrature integrates the same function the
    DGP draws from: per-unit conditional means average to the realized means."""
    static = panel[panel["t"] == panel["t"].min()]
    x = static[["X1", "X2", "X3", "X4"]].to_numpy()
    mean_amp = expected_loading_amplitude(x)
    realized = static[["loading_amp_1", "loading_amp_2"]].to_numpy()
    resid = realized - mean_amp  # noise-only deviation, mean zero per column
    se = resid.std(axis=0) / np.sqrt(len(resid))
    assert np.all(np.abs(resid.mean(axis=0)) < 4.0 * se + 1e-4)


def test_qg_calibration_invariant():
    """E[p(X, A; mu) | X] = p(X) for the cellwise long propensity (paper
    part1, quasi-Gaussian calibration; Gauss-Hermite over A ~ N(0, 1))."""
    nodes, w = np.polynomial.hermite_e.hermegauss(64)
    w = w / np.sqrt(2.0 * np.pi)
    p_short = np.linspace(0.05, 0.95, 19)
    for mu2 in (0.1, 0.3):
        p_long = _quasi_gaussian_long_propensity_binary(
            p_short[:, None], nodes[None, :], np.sqrt(mu2)
        )
        np.testing.assert_allclose(p_long @ w, p_short, atol=1e-9)


def test_simultaneous_assignment_cellwise_propensity_mu0():
    """With mu = 0 the cellwise assignment frequency P(G = g | G in {g, NT})
    matches the short cellwise propensity (odds cancellation, old paper
    eq. `cellwise_propensity`)."""
    n_obs, n_groups = 50_000, 4
    w_row = np.array([0.3, -0.6, 1.2, 0.4])
    features = np.tile(w_row, (n_obs, 1))
    xi = 0.75

    np.random.seed(SEED)
    a = np.zeros(n_obs)
    d_index, p_multinomial_short = _assign_treatment_simultaneous(
        features, xi, n_groups, a, mu=0.0
    )
    p_short = p_multinomial_short[0]

    for g in range(n_groups - 1):
        in_cell = (d_index == g) | (d_index == n_groups - 1)
        share = np.mean(d_index[in_cell] == g)
        p_cell = p_short[g] / (p_short[g] + p_short[-1])
        n_cell = in_cell.sum()
        tol = 4.0 * np.sqrt(p_cell * (1 - p_cell) / n_cell)
        assert abs(share - p_cell) < tol, f"cell {g}: {share} vs {p_cell}"


def test_sequential_assignment_marginal_matches_long_probabilities():
    """Sequential assignment realizes the analytic A-marginal group frequencies
    ``E_A[P(G = g | X, A)]`` from ``long_group_probabilities`` (the survival
    product ``q_g prod_{g'<g}(1 - q_{g'})`` the oracle relies on). Fixed
    features, mu > 0, Gauss-Hermite over A ~ N(0, 1)."""
    n_obs, n_groups, mu2 = 100_000, 4, 0.2
    w_row = np.array([0.3, -0.6, 1.2, 0.4])
    features = np.tile(w_row, (n_obs, 1))
    xi = 0.75

    np.random.seed(SEED)
    a = np.random.normal(size=n_obs)
    d_index, p_short = _assign_treatment_sequential(
        features, xi, n_groups, a, mu=np.sqrt(mu2)
    )

    # Analytic marginal P(G = g | X) = E_A[P(G = g | X, A)] via Gauss-Hermite on
    # the single unique feature row's short multinomial.
    nodes, w = np.polynomial.hermite_e.hermegauss(64)
    w = w / np.sqrt(2.0 * np.pi)
    p_long = long_group_probabilities(
        p_short[:1], nodes[None, :], mu2, assignment_method="sequential"
    )  # (1, 64, G)
    analytic = w @ p_long[0]  # (G,)

    realized = np.bincount(d_index, minlength=n_groups) / n_obs
    for g in range(n_groups):
        tol = 4.0 * np.sqrt(analytic[g] * (1 - analytic[g]) / n_obs)
        assert abs(realized[g] - analytic[g]) < tol, (
            f"group {g}: {realized[g]} vs {analytic[g]}"
        )


def test_outcome_construction(panel):
    """Potential outcomes, exposure, and treatment-effect heterogeneity."""
    nt = panel[np.isinf(panel["d"])]
    assert np.all(nt["delta_e"] == 0.0)
    np.testing.assert_array_equal(nt["y"], nt["y0"])

    treated = panel[np.isfinite(panel["d"])]
    pre = treated[treated["t"] < treated["d"]]
    post = treated[treated["t"] >= treated["d"]]
    np.testing.assert_array_equal(pre["y"], pre["y0"])
    np.testing.assert_array_equal(post["y"], post["y1"])
    np.testing.assert_allclose(post["y1"] - post["y0"], post["delta_e"], atol=1e-12)

    # delta_e = (1 + 0.1 X_1) * e with exposure e = t - d + 1 in post periods
    exposure = post["t"] - post["d"] + 1.0
    slope = post["delta_e"] / exposure
    per_unit = slope.groupby(post["id"]).agg(["min", "max"])
    np.testing.assert_allclose(per_unit["min"], per_unit["max"], atol=1e-12)


def test_anticipation_float_keeps_never_treated_units():
    """Float panels use +inf for never-treated; anticipation filtering keeps them."""
    df = make_confounded_did_data(
        n_obs=1500,
        dgp_type=1,
        mu2=0.1,
        gamma=GAMMA,
        time_type="float",
        anticipation_periods=1,
        include_never_treated=True,
        seed=SEED,
    )

    nt = df[np.isinf(df["d"])]
    assert not nt.empty
    assert nt["id"].nunique() > 0

    # With default n_periods=5 and one anticipation period, remaining t-grid
    # is still length 5 after the period shift.
    counts = nt.groupby("id")["t"].nunique()
    assert counts.nunique() == 1
    assert int(counts.iloc[0]) == 5
