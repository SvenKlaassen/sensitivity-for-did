"""Helpers built on the calibration engine.

The cell-membership rule, the ``1 - R2_alpha(mu2)`` curve used by the
calibration figure, and the R2 of the latent treatment index.
"""

from __future__ import annotations

import numpy as np
import statsmodels.api as sm
from scipy.stats import norm

from .calibration import (
    _P_CLIP,
    WEAK_OVERLAP_THRESHOLD,
    Representer,
    representer_second_moment,
)

__all__ = [
    "cell_membership",
    "latent_index_r2",
    "mckelvey_zavoina_r2",
    "one_minus_r2_curve",
]

CONTROL_GROUPS = ("never_treated", "not_yet_treated")


def cell_membership(
    d: np.ndarray,
    g: float,
    t_eval: float,
    control_group: str = "never_treated",
) -> tuple[np.ndarray, np.ndarray]:
    """Treated and eligible-control masks of one DiD cell, per doubleml's rule.

    Mirrors ``DoubleMLDIDBinary._preprocess_data`` at ``anticipation_periods=0``
    (the only setting this package fits): the comparison period is
    ``max(t_eval, g)``, and a unit is an eligible control if it never adopts or
    adopts strictly after that period. The two masks are disjoint and their union
    is the cell population.

    Single definition shared by the oracle sensitivity parameters
    (:func:`~did_sensitivity.sensitivity.oracle.oracle_sensitivity_parameters`)
    and the population targets
    (:func:`~did_sensitivity.simulation.population.true_cell_effects`): both must
    select the *same* units, or coverage is scored against a different population
    than the estimator targets -- a silent wrong answer rather than a failure.

    ``d`` is the cohort column of a ``time_type="float"`` panel (never-treated
    coded ``inf``), one entry per unit or per unit-period row.

    Notes
    -----
    The ``& ~treated`` term is doubleml's ``& (G_indicator == 0)``: redundant at
    zero anticipation (``d > max(t_eval, g) >= g`` already excludes the cohort)
    but kept so the two implementations read as one rule. **Introducing
    anticipation requires changing this helper**: doubleml then indexes forward
    in ``t_values`` from the comparison period, which is no longer
    ``max(t_eval, g)``.
    """
    d = np.asarray(d, dtype=float)
    if control_group not in CONTROL_GROUPS:
        raise ValueError(
            f"control_group must be one of {list(CONTROL_GROUPS)}, "
            f"got {control_group!r}."
        )
    treated = d == g
    never = np.isinf(d)
    if control_group == "never_treated":
        return treated, never
    later = (d > max(float(t_eval), float(g))) & ~treated
    return treated, never | later


# ---------------------------------------------------------------------------
# R2 of the latent treatment index in one cell, on the scale of mu2: mu2 is the
# share of the variation left over by the covariates, (long - short) / (1 - short).
# ---------------------------------------------------------------------------


def mckelvey_zavoina_r2(p: np.ndarray) -> float:
    """McKelvey--Zavoina R2 ``v / (1 + v)`` with ``v = Var(Phi^{-1}(p))``.

    The share of the variance of the latent treatment index explained by the
    covariates, on the scale of ``mu2``. Only for a *known* propensity: with an
    estimated one, use :func:`latent_index_r2`.
    """
    v = float(np.var(norm.ppf(p)))
    return v / (1.0 + v)


def latent_index_r2(d: np.ndarray, p_hat: np.ndarray) -> float:
    """McKelvey--Zavoina R2 of a probit of ``d`` on ``Phi^{-1}(p_hat)``.

    Estimates :func:`mckelvey_zavoina_r2` from an estimated propensity. The slope
    discounts spread in ``p_hat`` that does not predict ``d`` and undoes
    shrinkage. A negative slope is set to zero. ``p_hat`` must be out-of-fold,
    because in-sample predictions inflate the result.
    """
    z = norm.ppf(p_hat)
    if np.var(z) == 0.0:
        return 0.0
    design = np.column_stack((np.ones_like(z), z))
    slope = max(sm.Probit(d, design).fit(disp=0).params[1], 0.0)
    v = float(slope**2 * np.var(z))
    return v / (1.0 + v)


# ---------------------------------------------------------------------------
# Shared LightGBM kwargs helpers (deterministic base config + tuned overlay).
# Kept here -- a leaf module that imports nothing internal beyond calibration --
# so the oracle fitter (``oracle``), the per-rep learners (``cellwise``) and the
# offline tuner (``scripts/tune_boosting``) share one definition with no circular
# import.
# ---------------------------------------------------------------------------

# LightGBM keys forced for the determinism contract -- re-applied over any tuned
# values so a tuned parameter set can never override them.
_LGBM_FORCED_KEYS = (
    "random_state",
    "n_jobs",
    "deterministic",
    "force_col_wise",
    "verbose",
)
_LGBM_ROLES = ("ml_g", "ml_m")


def _boosting_kwargs(seed: int) -> dict:
    """LightGBM kwargs fixed for reproducibility (determinism contract).

    Single-threaded + ``deterministic`` + ``force_col_wise`` make the fit
    byte-identical across reruns; modest capacity regularizes the per-cell fit.
    """
    return dict(
        n_estimators=100,
        num_leaves=15,
        learning_rate=0.1,
        min_child_samples=50,
        random_state=seed,
        n_jobs=1,
        deterministic=True,
        force_col_wise=True,
        verbose=-1,
    )


def _lgbm_role_kwargs(seed: int, lgbm_params: dict | None, role: str) -> dict:
    """Deterministic LightGBM kwargs for one learner role, tuned values overlaid.

    ``lgbm_params`` is an optional ``{"ml_g": {...}, "ml_m": {...}}`` mapping (e.g.
    loaded from a committed ``simulations/tuned/*.json``); the role block is merged
    over the deterministic base config and the determinism keys are always re-forced.
    """
    base = _boosting_kwargs(seed)
    tuned = (lgbm_params or {}).get(role, {})
    return {**base, **tuned, **{k: base[k] for k in _LGBM_FORCED_KEYS}}


def one_minus_r2_curve(
    p_short: np.ndarray,
    alpha: Representer,
    mu2_grid: np.ndarray,
    n_nodes: int = 64,
    p_clip: float = _P_CLIP,
) -> np.ndarray:
    r"""Curve ``1 - R2_alpha(mu2)`` over ``mu2_grid``.

    Rises from 0 at ``mu2 = 0`` toward 1 as ``mu2`` nears the weak-overlap
    threshold ``1/2``. The numerator ``E[alpha_s^2]`` is computed once and reused.
    Every grid point must lie in ``[0, 1/2)``.

    Parameters
    ----------
    p_short : np.ndarray
        Sample of short propensities ``p(X)``, shape ``(n,)``.
    alpha : Representer
        Representer callable ``alpha(d, p)``.
    mu2_grid : np.ndarray
        Grid of ``mu2`` values, each in ``[0, 1/2)``.
    n_nodes : int
        Number of Gauss-Hermite nodes for the ``A`` integral.
    p_clip : float, default ``_P_CLIP``
        Propensity clip bound passed to :func:`~.calibration.representer_second_moment`.
    """
    mu2_grid = np.asarray(mu2_grid, dtype=float)
    if np.any(mu2_grid >= WEAK_OVERLAP_THRESHOLD) or np.any(mu2_grid < 0.0):
        raise ValueError(
            f"mu2_grid must lie in [0, {WEAK_OVERLAP_THRESHOLD}) (weak-overlap "
            "threshold)."
        )

    num = representer_second_moment(p_short, alpha, 0.0, n_nodes, p_clip=p_clip)
    out = np.empty(len(mu2_grid), dtype=float)
    for i, mu2 in enumerate(mu2_grid):
        den = representer_second_moment(
            p_short, alpha, float(mu2), n_nodes, p_clip=p_clip
        )
        out[i] = 1.0 - num / den
    return out
