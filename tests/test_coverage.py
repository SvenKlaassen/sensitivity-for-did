"""Functional test for the coverage simulation (cellwise frame)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from did_sensitivity.dgps import counterfactual_ite, make_confounded_did_data
from did_sensitivity.simulation import simulate_coverage

LEVEL = 0.90
SEED = 20260615
# The design must match the committed artifacts under ORACLE_DIR -- the harness
# reads its oracle parameters, true cell targets and aggregation weights from
# there and checks each against its provenance sidecar.
DGP_KWARGS = {"dgp_type": 1, "mu2": 0.15, "gamma": 3.8, "eps_scale": 5.0}
ORACLE_DIR = "results/oracle"


def _run(n_rep=20, n_obs=2000, oracle_dir=ORACLE_DIR, **kw):
    return simulate_coverage(
        n_rep=n_rep,
        n_obs=n_obs,
        dgp_kwargs=DGP_KWARGS,
        level=LEVEL,
        seed=SEED,
        oracle_dir=oracle_dir,
        **kw,
    )["cellwise"]


def test_sensitivity_adds_value_and_covers():
    """Under confounding the sensitivity CI covers far better than the standard
    CI (the value of the bounds), and its cell-averaged coverage is in a broad
    band around nominal. Relative + aggregate claims only -- robust to MC noise
    at this small budget.

    Coverage is one-sided per endpoint; the standard CI misses on the biased side,
    so we score each cell by its worse side ``min(lower, upper)`` and compare the
    cell averages."""
    cov = _run()

    sens = np.minimum(
        cov["sensitivity_lower_coverage"], cov["sensitivity_upper_coverage"]
    ).mean()
    std = np.minimum(
        cov["standard_lower_coverage"], cov["standard_upper_coverage"]
    ).mean()
    print(f"cell-avg worse-side coverage: sensitivity={sens:.3f}  standard={std:.3f}")

    # Bounds add value: sensitivity's worse-side coverage exceeds the standard's.
    # (A marginal per-side rate is a milder discriminator than joint two-sided
    # containment, so the margin is smaller than a joint-coverage test would use.)
    assert sens > std + 0.05, (sens, std)
    # Broad band around nominal (not a tight per-cell threshold).
    assert sens >= LEVEL - 0.15
    # Sensitivity intervals are at least as wide as the standard ones on average.
    sens_len = (
        cov["sensitivity_lower_length"] + cov["sensitivity_upper_length"]
    ).mean()
    std_len = (2 * cov["standard_ci_half_length"]).mean()
    assert sens_len >= std_len


def test_multi_estimand_blocks_and_determinism():
    """A multi-estimand run stacks per-estimand blocks in request order, the ATT
    block reproduces an ATT-only run exactly (one shared fit per rep either way),
    and the same seed gives an identical frame."""
    both = _run(n_rep=5, estimand=("ATT", "ATE"))
    assert list(both["estimand"].unique()) == ["ATT", "ATE"]

    att_only = _run(n_rep=5)
    att_block = both[both["estimand"] == "ATT"].reset_index(drop=True)
    pd.testing.assert_frame_equal(att_block, att_only)

    again = _run(n_rep=5, estimand=("ATT", "ATE"))
    pd.testing.assert_frame_equal(both, again)


def test_counterfactual_ite_matches_dgp():
    """On cohort-g units the counterfactual adoption-at-g effect reproduces the
    DGP's exported ``delta_e`` (which defines ``y1 = y0 + delta_e``) exactly;
    for never-treated units it is positive post-adoption -- the control-side
    counterfactual that the stored ``y1 - y0`` (identically zero there) cannot
    supply."""
    df = make_confounded_did_data(
        n_obs=2000, seed=SEED, time_type="float", **DGP_KWARGS
    )

    treated = df[np.isfinite(df["d"])]
    for (g, t), sub in treated.groupby(["d", "t"]):
        ite = counterfactual_ite(sub["X1"].to_numpy(), g, t)
        np.testing.assert_array_equal(ite, sub["delta_e"].to_numpy())

    nt = df[np.isinf(df["d"])]
    assert (nt["y1"] == nt["y0"]).all()
    g, t_post = treated["d"].min(), df["t"].max()
    assert counterfactual_ite(nt["X1"].to_numpy(), g, t_post).mean() > 0
