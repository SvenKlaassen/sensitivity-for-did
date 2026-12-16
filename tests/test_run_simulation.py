"""Functional test for the config-driven coverage runner + IO.

Minimal per CLAUDE.md testing policy: one end-to-end run and a byte-identical
rerun (determinism contract). The grid exercises the schema keys: a
multi-estimand base, two aggregation schemes, two sample-size rungs, both
calibration arms and both ``r2_alpha_source`` routes (the invalid
``posited x from_r_mu2`` cell is dropped, not errored).
"""

from __future__ import annotations

import pandas as pd

from did_sensitivity.simulation import (
    run_simulation,
    save_results,
    simulate_coverage,
)

CONFIG = {
    "base": {
        "n_rep": 3,
        "n_obs_oracle": 5000,
        "seed_master": 20260527,
        # mu2/gamma match the committed fitted-oracle table so the oracle arm
        # loads it (fast) rather than fitting boosting per scenario.
        "mu2": 0.15,
        "gamma": 3.8,
        "eps_scale": 5.0,
        "level": 0.90,
        "aggregation": ["eventstudy", "group"],
        "estimand": ["ATT", "ATU"],
        "posited": {"mu2": 0.15, "rho": 1.0, "cf_y": 0.15},
        "output_dir": "results/smoke",
        "oracle_dir": "results/oracle",
    },
    "grid": {
        "dgp_type": [1],
        "assignment_method": ["simultaneous"],
        "control_group": ["never_treated"],
        "n_obs": [300, 400],
        "sensitivity_input": ["oracle", "posited"],
        "r2_alpha_source": ["from_r_mu2", "from_mu2"],
    },
}

_SCEN_COLS = [
    "dgp_type",
    "assignment_method",
    "control_group",
    "n_obs",
    "sensitivity_input",
    "r2_alpha_source",
]


def test_runner_produces_both_frames():
    """One scenario runs end to end and returns non-empty cellwise + aggregated
    frames carrying the scenario columns, the estimand blocks and the
    coverage/length columns."""
    results = run_simulation(CONFIG)

    assert set(results) == {"cellwise_coverage", "aggregated_coverage", "nuisance_r2"}
    r2 = results["nuisance_r2"]
    assert set(_SCEN_COLS) <= set(r2.columns)
    assert r2[["r2_y_dx_mean", "r2_d_x_mean", "mcfadden_mean"]].max(axis=None) < 1.0
    assert (r2["r2_y_dx_mean"] > 0.0).all()
    cw = results["cellwise_coverage"]
    ag = results["aggregated_coverage"]

    assert len(cw) > 0 and len(ag) > 0
    cov_cols = {
        "sensitivity_lower_coverage",
        "sensitivity_upper_coverage",
        "standard_lower_coverage",
        "standard_upper_coverage",
        "sensitivity_lower_length",
        "sensitivity_upper_length",
        "standard_ci_half_length",
        "theta_s_bias",
        "theta_s_std",
        "sensitivity_lb_bias",
        "sensitivity_lb_std",
        "sensitivity_ub_bias",
        "sensitivity_ub_std",
        "n_rep",
    }
    assert set(_SCEN_COLS) <= set(cw.columns)
    assert cov_cols <= set(cw.columns)
    assert {"estimand", "g", "t_pre", "t_eval"} <= set(cw.columns)
    assert list(cw["estimand"].unique()) == ["ATT", "ATU"]
    assert set(_SCEN_COLS) <= set(ag.columns)
    assert cov_cols <= set(ag.columns)
    assert {"estimand", "scheme", "aggregation", "sign_free_share"} <= set(ag.columns)
    assert list(ag["scheme"].unique()) == ["eventstudy", "group"]
    # Scenario tags: both sample-size rungs are tagged and run, and the invalid
    # posited x from_r_mu2 cell is dropped, leaving three valid
    # (sensitivity_input, r2_alpha_source) combinations per rung.
    for frame in (cw, ag):
        assert sorted(frame["n_obs"].unique()) == [300, 400]
        counts = frame["n_obs"].value_counts()
        assert counts[300] == counts[400]
    valid = {
        ("oracle", "from_r_mu2"),
        ("oracle", "from_mu2"),
        ("posited", "from_mu2"),
    }
    for frame in (cw, ag):
        pairs = frame[["sensitivity_input", "r2_alpha_source"]].drop_duplicates()
        assert set(map(tuple, pairs.itertuples(index=False))) == valid


def test_save_results_byte_identical(tmp_path):
    """Two runs of the same config write byte-identical CSVs (determinism)."""
    a = save_results(run_simulation(CONFIG), tmp_path / "a", config=CONFIG)
    b = save_results(run_simulation(CONFIG), tmp_path / "b", config=CONFIG)

    for name in ("cellwise_coverage", "aggregated_coverage", "nuisance_r2"):
        assert a[name].read_bytes() == b[name].read_bytes()


def test_parallel_matches_serial():
    """n_jobs=2 reproduces the serial result exactly (ordered reduction keeps the
    parallel run byte/value-identical to n_jobs=1)."""
    # The production design, so the committed population artifacts apply (the
    # harness reads them rather than drawing its own population sample).
    kw = dict(
        n_rep=3,
        n_obs=400,
        dgp_kwargs={"dgp_type": 1, "mu2": 0.15, "gamma": 3.8, "eps_scale": 5.0},
        level=0.90,
        seed=20260527,
        oracle_dir="results/oracle",
    )
    serial = simulate_coverage(**kw, n_jobs=1)
    parallel = simulate_coverage(**kw, n_jobs=2)

    for frame in ("cellwise", "aggregated", "nuisance_r2"):
        pd.testing.assert_frame_equal(serial[frame], parallel[frame])
