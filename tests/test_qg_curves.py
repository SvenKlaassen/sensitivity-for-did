"""Tests for the quasi-Gaussian calibration curves (sensitivity package)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from did_sensitivity.sensitivity import (
    WEAK_OVERLAP_THRESHOLD,
    conditional_second_moment,
    estimand_representer,
    ipw_representer,
    long_propensity,
    one_minus_r2_curve,
    r2_alpha,
    representer_second_moment,
)

ESTIMANDS = ["ATE", "ATT", "ATU", "GATE"]


def _propensity_sample(n: int = 50_000, seed: int = 20260611):
    """5-feature logit propensity sample with good overlap."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 5))
    beta = np.array([0.8, -0.5, 0.3, 0.6, -0.4])
    p = 1.0 / (1.0 + np.exp(-(x @ beta)))
    mask = x[:, 0] > 0.0
    return p, mask


def _alpha(name, p, mask):
    # p1 scales ATT/ATU by a constant that cancels in the R2 ratios under test.
    return estimand_representer(
        name, p, p1=float(p.mean()), mask=mask if name == "GATE" else None
    )


@pytest.fixture(scope="module")
def sample():
    return _propensity_sample()


def test_long_propensity_formula(sample):
    """long_propensity equals Phi((Phi^{-1}(p) - mu a) / sqrt(1 - mu^2))."""
    p, _ = sample
    a = np.linspace(-3, 3, 11)
    for mu2 in (0.1, 0.3, 0.49):
        mu = np.sqrt(mu2)
        expected = norm.cdf(
            (norm.ppf(p[:11, None]) - mu * a[None, :]) / np.sqrt(1 - mu2)
        )
        np.testing.assert_allclose(
            long_propensity(p[:11, None], a[None, :], mu2), expected, atol=1e-12
        )


def test_long_propensity_mu2_zero_identity(sample):
    p, _ = sample
    a = np.linspace(-3, 3, 11)
    out = long_propensity(p[:11, None], a[None, :], 0.0)
    np.testing.assert_array_equal(out, np.broadcast_to(p[:11, None], out.shape))


def test_calibration_invariant(sample):
    """E[p(X, A; mu) | X] = p(X): the conditional mean of the long propensity."""
    p, _ = sample
    nodes, w = np.polynomial.hermite_e.hermegauss(64)
    w = w / np.sqrt(2.0 * np.pi)
    p_long = long_propensity(p[:2000, None], nodes[None, :], 0.3)
    np.testing.assert_allclose(p_long @ w, p[:2000], atol=1e-9)


def test_one_minus_r2_zero_at_mu2_zero(sample):
    p, mask = sample
    for name in ESTIMANDS:
        curve = one_minus_r2_curve(p, _alpha(name, p, mask), np.array([0.0]))
        assert curve[0] == pytest.approx(0.0, abs=1e-12)
        assert r2_alpha(p, _alpha(name, p, mask), 0.0) == pytest.approx(1.0)


def test_curve_monotone_increasing(sample):
    p, mask = sample
    grid = np.linspace(0.0, 0.49, 14)
    for name in ESTIMANDS:
        curve = one_minus_r2_curve(p, _alpha(name, p, mask), grid)
        assert np.all(np.diff(curve) >= -1e-9), f"{name} not monotone"
        assert np.all((curve >= 0.0) & (curve <= 1.0))


def test_curve_approaches_one_near_threshold(sample):
    """All inverse-propensity estimands diverge at mu2 = 1/2, so 1 - R2 -> 1."""
    p, mask = sample
    for name in ESTIMANDS:
        curve = one_minus_r2_curve(
            p, _alpha(name, p, mask), np.array([0.49]), p_clip=1e-10
        )
        assert curve[0] > 0.95, f"{name} did not approach 1 near threshold"


def test_weak_overlap_domain_guard(sample):
    p, mask = sample
    alpha = _alpha("ATE", p, mask)
    assert WEAK_OVERLAP_THRESHOLD == 0.5
    for bad in (0.5, 0.7, -0.1):
        with pytest.raises(ValueError):
            representer_second_moment(p, alpha, bad)
    with pytest.raises(ValueError):
        one_minus_r2_curve(p, alpha, np.array([0.4, 0.55]))


def test_bounded_representer_finite_beyond_half(sample):
    """A representer without a propensity pole stays finite past mu2 = 1/2.

    conditional_second_moment is valid on [0, 1); only the population helper
    imposes the [0, 1/2) weak-overlap guard.
    """
    p, _ = sample

    def alpha(d, q):  # bounded: alpha(1) = 1, alpha(0) = -1
        return np.ones_like(q) if d == 1 else -np.ones_like(q)

    val = float(np.mean(conditional_second_moment(p, alpha, 0.7)))
    assert np.isfinite(val)
    assert val == pytest.approx(1.0, abs=1e-9)  # E[1] = 1 for all mu2


def test_determinism(sample):
    p, mask = sample
    grid = np.linspace(0.0, 0.49, 14)
    for name in ESTIMANDS:
        c1 = one_minus_r2_curve(p, _alpha(name, p, mask), grid)
        c2 = one_minus_r2_curve(p, _alpha(name, p, mask), grid)
        np.testing.assert_array_equal(c1, c2)


def test_ipw_representer_recovers_ate_kernel(sample):
    """For ATE, E[alpha^2 | X] at mu2 = 0 equals 1 / (p (1 - p))."""
    p, _ = sample
    alpha = ipw_representer(np.ones(len(p)), np.ones(len(p)))
    cond = conditional_second_moment(p, alpha, 0.0, p_clip=1e-10)
    np.testing.assert_allclose(cond, 1.0 / (p * (1.0 - p)), rtol=1e-12)
