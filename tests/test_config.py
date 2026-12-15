"""Functional tests for the shared design declaration and the artifact contract.

Minimal per CLAUDE.md testing policy: one test that the real configs resolve
against one design, and one that the artifact naming + provenance guard hold.
"""

from __future__ import annotations

import json

import pytest
import yaml

from did_sensitivity.simulation import load_config, oracle_stem
from did_sensitivity.simulation.config import GRID_KEY_ORDER
from did_sensitivity.simulation.coverage import _load_lgbm_params, _resolve_lgbm_spec

DESIGN = "simulations/config/design.yaml"
SWEEPS = [
    "simulations/config/smoke.yaml",
    "simulations/config/sweep_dgp1.yaml",
    "simulations/config/sweep_dgp1_nyt.yaml",
    "simulations/config/sweep_dgp1_seq.yaml",
    "simulations/config/sweep_dgp1_seq_nyt.yaml",
]


def test_every_sweep_inherits_one_design():
    """No sweep restates a design parameter, all five resolve to the same values,
    run-specific keys still win, and the resolved grid follows the canonical axis
    order -- which fixes the scenario enumeration and hence the CSV row order."""
    design = load_config(DESIGN)
    shared = (
        "seed_master",
        "mu2",
        "gamma",
        "eps_scale",
        "level",
        "estimand",
        "posited",
    )

    for path in SWEEPS:
        raw = yaml.safe_load(open(path, encoding="utf-8"))
        assert raw["extends"] == "design.yaml", path
        assert not set(raw.get("base", {})) & set(shared), path

        resolved = load_config(path)
        assert "extends" not in resolved
        for key in shared:
            assert resolved["base"][key] == design["base"][key], (path, key)
        assert resolved["base"]["output_dir"] == raw["base"]["output_dir"], path
        assert list(resolved["grid"]) == [
            k for k in GRID_KEY_ORDER if k in resolved["grid"]
        ], path


def test_artifact_naming_and_provenance_guard(tmp_path):
    """The stem convention reproduces the committed artifact filenames (which the
    ``\\input`` references in docs/ depend on), and a cache tuned under another
    design is refused rather than applied silently."""
    assert oracle_stem(1, "simultaneous") == "dgp1_nt"
    assert oracle_stem(1, "sequential") == "dgp1_seq_nt"
    assert oracle_stem(4, "sequential", "never_treated") == "dgp4_seq_nt"
    assert oracle_stem(4, "simultaneous", "not_yet_treated") == "dgp4_nyt"

    cache = tmp_path / "lgbm.json"
    cache.write_text(
        json.dumps(
            {
                "ml_g": {"num_leaves": 15},
                "ml_m": {"num_leaves": 15},
                "meta": {"dgp_type": 1, "mu2": 0.15, "gamma": 3.8},
            }
        ),
        encoding="utf-8",
    )
    # Matching design loads; the unrecorded n_obs cannot be checked, so it is skipped.
    params = _load_lgbm_params(
        str(cache), expect={"dgp_type": 1, "mu2": 0.15, "gamma": 3.8, "n_obs": 5000}
    )
    assert set(params) == {"ml_g", "ml_m"}

    with pytest.raises(ValueError, match="different design"):
        _load_lgbm_params(str(cache), expect={"dgp_type": 4, "mu2": 0.15})


def test_lgbm_template_resolves_per_rung():
    """The design's cache template names one file per (dgp_type, n_obs) rung, a
    literal path resolves to itself, and an unknown placeholder is refused."""
    fields = {
        "dgp_type": 4,
        "n_obs": 500,
        "nuisance": "nonlinear",
        "assignment_method": "simultaneous",
        "control_group": "never_treated",
    }
    template = load_config(DESIGN)["base"]["lgbm_params"]
    assert (
        _resolve_lgbm_spec(template, fields)
        == "simulations/tuned/lgbm_dgp4_nonlinear_n500.json"
    )
    assert _resolve_lgbm_spec(template, {**fields, "n_obs": 5000}).endswith(
        "n5000.json"
    )

    assert _resolve_lgbm_spec("tuned/literal.json", fields) == "tuned/literal.json"
    assert _resolve_lgbm_spec(None, fields) is None

    with pytest.raises(ValueError, match="unknown placeholder"):
        _resolve_lgbm_spec("tuned/lgbm_{mu2}.json", fields)
