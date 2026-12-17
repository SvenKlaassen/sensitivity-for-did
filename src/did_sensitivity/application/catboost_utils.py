"""Shared deterministic CatBoost kwargs for the Dobkin application notebooks.

Mirrors the LightGBM pattern in ``did_sensitivity.sensitivity.utils``
(``_boosting_kwargs`` / ``_lgbm_role_kwargs``): a fixed base config plus a
tuned per-role overlay, with the determinism keys always re-forced last so a
tuned parameter set can never override them. ``tuning_catboost.ipynb``
(offline search) and ``sensitivity_catboost.ipynb`` (the fitted spec) both
import this so the two notebooks cannot drift apart on what "deterministic"
means.
"""

from __future__ import annotations

CATBOOST_FORCED_KEYS = (
    "random_seed",
    "thread_count",
    "verbose",
    "allow_writing_files",
)
CATBOOST_ROLES = ("ml_g", "ml_m")


def catboost_base_kwargs(seed: int) -> dict:
    """CatBoost kwargs fixed for reproducibility.

    Single-threaded + fixed ``random_seed`` make the fit reproducible;
    ``allow_writing_files=False`` keeps CatBoost from littering a
    ``catboost_info/`` directory next to the notebook.
    """
    return dict(
        iterations=200,
        depth=4,
        learning_rate=0.05,
        l2_leaf_reg=3.0,
        random_seed=seed,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )


def catboost_role_kwargs(seed: int, catboost_params: dict | None, role: str) -> dict:
    """Deterministic CatBoost kwargs for one learner role, tuned values overlaid.

    ``catboost_params`` is an optional ``{"ml_g": {...}, "ml_m": {...}}``
    mapping (e.g. loaded from ``applications/dobkin/**/tuned/*.json``); the role
    block is merged over the deterministic base config and the determinism
    keys are always re-forced.
    """
    base = catboost_base_kwargs(seed)
    tuned = (catboost_params or {}).get(role, {})
    return {**base, **tuned, **{k: base[k] for k in CATBOOST_FORCED_KEYS}}
