"""Cellwise short target estimates and sensitivity bounds per DiD cell.

For every Callaway--Sant'Anna cell ``k = (g, t_pre, t_eval)`` this module
computes the short target ``theta_s,k`` (with a confidence interval) and the
omitted-variable-bias sensitivity bounds ``theta_s,k +/- |bias_k|`` from the
identity (part2 eq. ``ovb_identity_k``)::

    bias_k = rho_k * sqrt(R2_Y,k) * sqrt((1 - R2_alpha,k) / R2_alpha,k) * S_k,

with the identified scale ``S_k = sqrt(sigma2_s,k * nu2_s,k)`` (part2 eq.
``R2_def_k``): ``sigma2_s,k = E_k[(dY - g_s)^2]`` the short outcome residual
variance and ``nu2_s,k = E_k[alpha_s^2]`` the short representer second moment
of the target estimand. The scale and the short propensity are identified from
data; the sensitivity inputs ``R2_Y,k``, ``rho_k`` and ``mu2_k`` (or
``R2_alpha,k`` directly) are chosen by the analyst / supplied by the oracle
(part2:142).

The default target is the cell ATT; ``estimand`` selects ATE/ATT/ATU per the
per-estimand score rows of appendix Table ``tab:no_scores_ATE_ATT_ATU``, with
one ``mu2`` calibrating the treatment side coherently across all three
(the paper's Contribution 1). All estimands run through the same generic
weighted-target score path on the same fit and nuisances; the output is always
one wide frame with the shared columns once and the estimand-dependent columns
prefixed (``att_``/``ate_``/``atu_``). See the ``estimand`` caveats on
:func:`cellwise_bounds`. The per-cell body is the public
:func:`estimand_cell`, usable directly with user-supplied cross-fitted
nuisance predictions.

Estimation reuses ``doubleml``'s multi-period DiD machinery as the nuisance
provider: a single ``DoubleMLDIDMulti`` fit produces the cross-fitted short
nuisances ``(p_k, g_k(0,.), g_k(1,.))`` per cell -- no second fit. The point
estimate ``theta_s,k`` and its SE are the mean / scaled sd of the orthogonal
target score below (for the ATT this agrees with doubleml's coef/se up to its
Hajek in-sample normalization of the control weight, a finite-sample
difference). The treatment-side ``R2_alpha,k = nu2_s,k / nu2_k(mu2)`` is the
ratio of the two representer scales, each estimated by the mean of its
Neyman-orthogonal propensity-functional signal (appendix
``prop:no_score_R2mu``, ``eq:Gamma_signals_def``) rather than by a plug-in at
the fitted propensity -- a plug-in ratio is first-order biased in ``m_hat`` and
that bias does not shrink with ``n``. At ``mu2 = 0`` the long signal reduces to
the short one, so the ratio is exactly 1. When ``r2_alpha`` is supplied
directly it is taken as given.

The bound-endpoint confidence interval uses the **full** Neyman-orthogonal
influence functions of part1 Table ``tab:orth_scores_bounds_intro``::

    psi_theta_pm = psi_theta +/- |rho| C_Y [ C_D(r) psi_S + S C_D'(r) psi_r ]

with ``C_D(r) = sqrt((1-r)/r)`` and ``C_D'(r) = -1/(2 r^2 C_D(r))``. The
short-target score ``psi_theta`` is the generic weighted-target score (for the
ATT it reduces algebraically to the efficient ATT / Sant'Anna--Zhao DR-DiD
score, Remark ``att_reduction``); the scale score ``psi_S`` is the delta-method
combination of the residual-variance and representer-moment scores; and
``psi_r`` is the ratio score of ``r = R2_alpha,k`` (appendix ``eq:psir_def``).
The standard error is the root mean square of that score over ``sqrt(n_k)``, so
the CI propagates the estimation uncertainty of ``theta_s,k``, the scale ``S_k``
and the calibrated ratio ``r`` (with their covariances) -- not just the
short-target SE. The remaining sensitivity inputs ``R2_Y,k`` and ``rho_k`` are
fixed by assumption. The marginal shares ``p1``/``p0`` in the weights are the
sample analogs ``mean(D)``/``1 - mean(D)``; the scores are centered with the
realized weight ``ell(D, X)``, which accounts for estimating them. At ``r = 1``
the bias is zero and so is the bias part of the score.

When ``r2_alpha`` is supplied directly (``r2_alpha_source="from_r_mu2"``) the
long representer signal is the short one rescaled by that fixed ratio, so
``psi_r`` collapses to exactly zero and the endpoint score reduces to the
fixed-``r`` form (``ci_method="if_endpoint_rfixed"`` vs ``if_endpoint_rfit``).
A ``std_ci_*`` standard CI around the point estimate is reported alongside.

Confidence-level convention: ``z = norm.ppf(level)`` expands each endpoint
one-sidedly, so both the sensitivity and standard intervals are one-sided at
level ``level`` on each side -- equivalently a two-sided ``2*level - 1``
interval (matching the previous implementation's ``confint(2*level - 1)``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import d2_log_loss_score, r2_score

from ..dgps import DEFAULT_X_COLS
from .calibration import (
    _LONG_CLIP,
    _P_CLIP,
    WEAK_OVERLAP_THRESHOLD,
    _normalize_estimands,
    _validate_estimand,
    long_representer_signal,
    short_representer_signal,
)
from .utils import _LGBM_ROLES, _lgbm_role_kwargs, latent_index_r2

__all__ = [
    "CellwiseResult",
    "cellwise_bounds",
    "estimand_cell",
    "fit_cellwise",
    "fit_cellwise_from_fit",
    "normalize_sensitivity",
]

# Propensity clipping inside the DoubleML fit (``ps_processor_config``), raised from
# doubleml's 1e-2 default.
# The representer signals' orthogonal correction terms scale as 1/p^2 (ATU) and
# 1/(1-p)^2 (ATT), so at 1e-2 a handful of tail observations can dominate -- and
# flip the sign of -- the representer moment E[Gamma_nu2s], which then propagates
# into r(mu2) and s_scale. Weak overlap bounds the propensity away from 0 and 1;
# this is the DGP's own group-probability bound and removes the sign flips at
# every sample size tested (n = 5k / 20k / 50k, ATE/ATT/ATU).
_TRIMMING_THRESHOLD = 0.05

# Band for the treatment-side ratio. The *score* clips on both sides, since
# C_D'(r) = -1/(2 r^2 C_D(r)) diverges as r -> 1. The estimated *point* ratio is
# floored at _R_CLIP[0] only (C_D(r) -> inf as r -> 0) and keeps 1.0 as its upper
# bound, which is the true constraint and leaves r == 1 exact at mu2 = 0.
_R_CLIP = (1e-2, 1.0 - 1e-2)

# nu2_short = mean(gamma_nu2s) is a Neyman-orthogonal (not plug-in) estimate of
# E[alpha_s^2] and can go negative in finite samples (a "surprising" unit --
# e.g. a control with m_hat near 1 for ATT -- contributes a term that blows up
# as m_hat -> the boundary its status contradicts), crashing s_scale =
# sqrt(sigma2 * nu2_short). Floored at a small positive eps rather than at 0:
# an eps-floor is asymptotically inert (binds with probability -> 0 as the
# true nu2_short is generically bounded away from it), matching the existing
# _R_CLIP precedent for the same underlying reason.
_NU2_SHORT_FLOOR = 1e-3

# nu2_long is estimated independently of nu2_short (its own orthogonal score,
# `long_representer_signal`), so nothing enforces the population constraint
# nu2_long >= nu2_short in a finite sample -- and the long-side score has a
# heavier tail (the mu2-mixture integral amplifies boundary-adjacent units
# more than the short-side score does), so it violates that ordering often
# under a noisy/flexible propensity fit. Reconstructing nu2_long from the
# (already-floored) nu2_short via nu2_long = nu2_short + max(delta, eps_delta)
# enforces r2a <= 1 by construction. eps_delta must be > 0, not 0: flooring
# delta at exactly 0 pins r2a = nu2_short/nu2_long = 1 whenever the raw delta
# is negative, i.e. C_D(1) = 0 -- a *zero-width* bound in exactly the cells
# that are most degenerate, the wrong (anti-conservative) direction. eps_delta
# is calibrated instead so that when nu2_short *and* delta both hit their
# floors, r2a lands on the existing _R_CLIP[0] = 0.01 floor -- the same
# conservative fallback already used elsewhere for "this ratio isn't
# trustworthy" -- rather than an arbitrary new constant.
_NU2_LONG_DELTA_FLOOR = _NU2_SHORT_FLOOR * (1.0 / _R_CLIP[0] - 1.0)


def _c_d(r: float | np.ndarray) -> float | np.ndarray:
    """Treatment-side bias multiplier ``C_D(r) = sqrt((1 - r) / r)``."""
    return np.sqrt((1.0 - r) / r)


# Minimum treated share p1 in a cell: below this the ATT score (which divides by
# p1) is undefined, so we fail loudly rather than clip (a data/grid problem).
_P1_MIN = 1e-3

#: ``ci_method`` tag by treatment-side route. Both routes use the full endpoint
#: score of part1 Table ``tab:orth_scores_bounds_intro``, including the
#: sensitivity-input term ``S C_D'(r) psi_r``. When ``r2_alpha`` is supplied
#: (``from_r_mu2``) the long signal is the short one rescaled by that fixed ratio,
#: so ``psi_r`` collapses to exactly zero and the score reduces to the fixed-``r``
#: form; the tag records which route produced it.
_CI_METHOD = {
    "from_r_mu2": "if_endpoint_rfixed",
    "from_mu2": "if_endpoint_rfit",
}

# Keys identifying a DiD cell, in the canonical return sort order.
_CELL_KEYS = ["g", "t_pre", "t_eval"]

# Estimand-independent columns of the cellwise frame: repeated once (unprefixed) in
# a multi-estimand wide frame, with all other columns prefixed per estimand.
_SHARED_CELL_COLS = ["g", "t_pre", "t_eval", "delta_t", "sigma2", "n_obs", "ci_method"]


def _cell_key(gt: tuple) -> tuple[float, float, float]:
    """Canonical ``(g, t_pre, t_eval)`` float key for a doubleml gt-combination."""
    return (float(gt[0]), float(gt[1]), float(gt[2]))


def normalize_sensitivity(
    sensitivity: pd.DataFrame | dict,
    gt_combinations: list[tuple],
    *,
    r2_alpha_source: str,
    estimand: str = "ATT",
) -> pd.DataFrame:
    """Build the strict per-cell ``sensitivity_df`` for :func:`cellwise_bounds`.

    Convenience preprocessor that keeps the scalar-broadcast / oracle-mapping
    logic out of the core estimator. Accepts either

    - a per-cell table (e.g. the output of
      :func:`~did_sensitivity.sensitivity.oracle.oracle_sensitivity_parameters`):
      the shared ``cf_y`` -> ``R2_y`` column and the ``estimand``-prefixed
      ``{e}_cf_d`` -> ``r_mu2``, ``{e}_rho`` -> ``rho``, ``{e}_mu2`` -> ``mu2``
      columns are selected/renamed; rows are aligned to ``gt_combinations`` by
      ``(g, t_pre, t_eval)``; or
    - a mapping / dict of scalars ``{"R2_y", "rho", and "mu2" or "r_mu2"}``
      broadcast to every cell in ``gt_combinations`` (``estimand`` ignored --
      user scalars are unprefixed).

    Parameters
    ----------
    sensitivity : pandas.DataFrame or dict
        Per-cell table or scalar mapping (see above).
    gt_combinations : list of tuple
        ``(g, t_pre, t_eval)`` cells, e.g. ``dml_did.gt_combinations``.
    r2_alpha_source : {"from_mu2", "from_r_mu2"}
        Which treatment-side column the result must carry: ``"from_mu2"`` keeps
        ``mu2``, ``"from_r_mu2"`` keeps ``r_mu2``.
    estimand : str, default "ATT"
        Which estimand block of a prefixed per-cell table to select. The
        returned frame is always unprefixed (one estimand per call).

    Returns
    -------
    pandas.DataFrame
        One row per cell with ``g, t_pre, t_eval, R2_y, rho`` and the selected
        treatment-side column. Not validated here -- :func:`cellwise_bounds`
        validates the final frame.
    """
    keys = [_cell_key(gt) for gt in gt_combinations]
    tcol = _treatment_col(r2_alpha_source)

    if isinstance(sensitivity, dict):
        cols = {
            "R2_y": float(sensitivity["R2_y"]),
            "rho": float(sensitivity["rho"]),
            tcol: float(sensitivity[tcol]),
        }
        out = pd.DataFrame(keys, columns=_CELL_KEYS)
        for name, val in cols.items():
            out[name] = val
        return out

    prefix = _validate_estimand(estimand).lower() + "_"
    rename = {
        "cf_y": "R2_y",
        f"{prefix}cf_d": "r_mu2",
        f"{prefix}rho": "rho",
        f"{prefix}mu2": "mu2",
    }
    src = sensitivity.rename(columns=rename).copy()
    missing = {*_CELL_KEYS, "R2_y", "rho", tcol} - set(src.columns)
    if missing:
        raise ValueError(
            f"sensitivity table is missing columns {sorted(missing)} for "
            f"estimand={estimand!r} (expected the prefixed oracle schema)."
        )
    for col in _CELL_KEYS:
        src[col] = src[col].astype(float)
    out = pd.DataFrame(keys, columns=_CELL_KEYS).merge(
        src[[*_CELL_KEYS, "R2_y", "rho", tcol]], on=_CELL_KEYS, how="left"
    )
    return out


def _treatment_col(r2_alpha_source: str) -> str:
    if r2_alpha_source == "from_mu2":
        return "mu2"
    if r2_alpha_source == "from_r_mu2":
        return "r_mu2"
    raise ValueError(
        f"r2_alpha_source must be 'from_mu2' or 'from_r_mu2', got {r2_alpha_source!r}."
    )


def _sensitivity_by_estimand(
    sensitivity_df: pd.DataFrame | dict,
    estimands: list[str],
    gt_combinations: list[tuple],
    r2_alpha_source: str,
) -> dict[str, pd.DataFrame]:
    """Validated per-estimand sensitivity frames; a single frame broadcasts.

    ``sensitivity_df`` is either one frame (applied to every requested estimand,
    the scalar/back-compat path) or a mapping ``{estimand: frame}`` carrying
    estimand-specific inputs (e.g. the oracle's per-estimand ``rho``/``mu2``
    selected via :func:`normalize_sensitivity`). Every frame passes
    :func:`_validate_sensitivity`; mapping keys are normalized and must cover
    the requested estimands.
    """
    if isinstance(sensitivity_df, pd.DataFrame):
        sens = _validate_sensitivity(sensitivity_df, gt_combinations, r2_alpha_source)
        return {e: sens for e in estimands}
    by_e = {_validate_estimand(k): v for k, v in sensitivity_df.items()}
    missing = set(estimands) - set(by_e)
    if missing:
        raise ValueError(
            f"sensitivity_df mapping is missing estimand(s) {sorted(missing)} "
            f"(has {sorted(by_e)})."
        )
    return {
        e: _validate_sensitivity(by_e[e], gt_combinations, r2_alpha_source)
        for e in estimands
    }


def _validate_sensitivity(
    sensitivity_df: pd.DataFrame,
    gt_combinations: list[tuple],
    r2_alpha_source: str,
) -> pd.DataFrame:
    """Strict contract check; returns the frame indexed by the cell key."""
    tcol = _treatment_col(r2_alpha_source)
    required = {*_CELL_KEYS, "R2_y", "rho", tcol}
    missing = required - set(sensitivity_df.columns)
    if missing:
        raise ValueError(
            f"sensitivity_df is missing required columns {sorted(missing)} "
            f"for r2_alpha_source={r2_alpha_source!r}."
        )

    df = sensitivity_df.copy()
    for col in _CELL_KEYS:
        df[col] = df[col].astype(float)
    df = df.set_index(_CELL_KEYS)

    if df.index.has_duplicates:
        dups = df.index[df.index.duplicated()].tolist()
        raise ValueError(f"sensitivity_df has duplicate cell keys: {dups}.")

    if df[["R2_y", "rho", tcol]].isna().any().any():
        raise ValueError("sensitivity_df has missing (NaN) sensitivity values.")

    cell_keys = {_cell_key(gt) for gt in gt_combinations}
    have = set(df.index)
    extra, absent = have - cell_keys, cell_keys - have
    if extra or absent:
        raise ValueError(
            "sensitivity_df cells must match the model's gt_combinations exactly "
            f"(extra={sorted(extra)}, missing={sorted(absent)})."
        )

    r2_y = df["R2_y"].to_numpy()
    rho = df["rho"].to_numpy()
    if np.any((r2_y < 0.0) | (r2_y > 1.0)):
        raise ValueError("R2_y must lie in [0, 1].")
    if np.any((rho < -1.0) | (rho > 1.0)):
        raise ValueError("rho must lie in [-1, 1].")
    tval = df[tcol].to_numpy()
    if r2_alpha_source == "from_mu2":
        if np.any((tval < 0.0) | (tval >= WEAK_OVERLAP_THRESHOLD)):
            raise ValueError(f"mu2 must lie in [0, {WEAK_OVERLAP_THRESHOLD}).")
    else:
        if np.any((tval <= 0.0) | (tval > 1.0)):
            raise ValueError("r_mu2 must lie in (0, 1].")
    return df


def _extract_cell_predictions(dml_did, k_idx: int) -> dict[str, np.ndarray]:
    """Cross-fitted short nuisances for cell ``k_idx`` from a fitted model.

    Reads ``doubleml``'s own out-of-fold predictions (no refit): the outcome
    ``y``, treatment indicator ``d``, propensity ``m_hat`` and the two outcome
    regressions ``g_hat0``, ``g_hat1`` for the cell population, each shape
    ``(n_k,)``, plus ``unit_idx``, the row-aligned positions of the cell's units
    among the sorted unit ids (needed by the unit-level aggregation).
    """
    from doubleml.did.utils._did_utils import _get_id_positions

    model = dml_did.modellist[k_idx]
    ids = model.id_positions

    def _pred(name: str) -> np.ndarray:
        return _get_id_positions(model.predictions[name], ids)[:, 0, 0].ravel()

    return {
        "y": model._y_data_subset.ravel(),
        "d": model._g_data_subset.ravel().astype(float),
        "m_hat": _pred("ml_m"),
        "g_hat0": _pred("ml_g0"),
        "g_hat1": _pred("ml_g1"),
        "unit_idx": np.asarray(ids),
    }


def _make_learners(nuisance: str, seed: int, lgbm_params: dict | None = None):
    """Build the ``(ml_g, ml_m)`` learner pair for the requested nuisance mode.

    ``"linear"`` (default) gives the correctly-specified DGP1 learners
    (``LinearRegression`` / ``LogisticRegression``, matching the paper's part3
    tables). ``"nonlinear"`` gives gradient-boosted learners
    (``LGBMRegressor`` / ``LGBMClassifier``) under the deterministic
    :func:`~did_sensitivity.sensitivity.utils._boosting_kwargs` config (paper's
    ``nuisance-estimation=nonlinear``, used by the appendix's gradient-boosted
    tables). A single flag drives both ``g`` and ``m``, matching the paper.

    ``"constant"`` gives dummy mean/prior learners (``DummyRegressor`` /
    ``DummyClassifier``) that fit nothing -- used only where the caller reads the
    aggregation structure and never the nuisance estimates (the oracle-draw fit in
    :func:`~did_sensitivity.simulation.population.aggregation_structure`), so no
    real nuisance model is worth its cost. Not a valid inference mode.

    ``lgbm_params`` optionally overlays tuned LightGBM kwargs per role -- a
    mapping ``{"ml_g": {...}, "ml_m": {...}}`` (e.g. loaded from a committed
    ``simulations/tuned/*.json``) merged over the deterministic base config; the
    determinism keys are always re-forced and cannot be tuned. Only valid with
    ``nuisance="nonlinear"``.
    """
    if lgbm_params is not None:
        if nuisance != "nonlinear":
            raise ValueError("lgbm_params applies only to nuisance='nonlinear'.")
        unknown = set(lgbm_params) - set(_LGBM_ROLES)
        if unknown:
            raise ValueError(
                f"lgbm_params keys must be in {_LGBM_ROLES}, got {sorted(unknown)}."
            )
    if nuisance == "linear":
        return LinearRegression(), LogisticRegression(random_state=seed)
    if nuisance == "nonlinear":
        from lightgbm import LGBMClassifier, LGBMRegressor

        return (
            LGBMRegressor(**_lgbm_role_kwargs(seed, lgbm_params, "ml_g")),
            LGBMClassifier(**_lgbm_role_kwargs(seed, lgbm_params, "ml_m")),
        )
    if nuisance == "constant":
        return DummyRegressor(), DummyClassifier(strategy="prior")
    raise ValueError(
        f"nuisance must be 'linear', 'nonlinear' or 'constant', got {nuisance!r}."
    )


def _fit_did_multi(
    df: pd.DataFrame,
    x_cols: tuple[str, ...],
    control_group: str,
    seed: int,
    nuisance: str = "linear",
    lgbm_params: dict | None = None,
):
    """Fit one ``DoubleMLDIDMulti`` for the determinism contract.

    The cross-fitting sample split is drawn at construction from the numpy global
    RNG, so the seed is set *before* construction. Shared by :func:`cellwise_bounds`
    and :func:`~did_sensitivity.sensitivity.aggregation.aggregated_bounds` so both
    consume the same fitted nuisances. ``nuisance`` selects the learner pair via
    :func:`_make_learners` (``"linear"`` default, ``"nonlinear"`` = gradient-boosted).

    The propensity clipping threshold is raised from doubleml's 1e-2 default to
    :data:`_TRIMMING_THRESHOLD` via ``ps_processor_config``; clipping inside the fit
    means doubleml's own score and the sensitivity scores read the same propensity.

    ``gt_combinations="universal"`` fixes every cell's baseline period at the
    last pre-treatment period ``g-1`` (both pre- and post-treatment cells), so
    it must match :func:`~did_sensitivity.sensitivity.oracle.cs_cell_grid`'s
    grid exactly -- :func:`_validate_sensitivity` raises on any mismatch.
    """
    from doubleml.data import DoubleMLPanelData
    from doubleml.did import DoubleMLDIDMulti
    from doubleml.utils import PSProcessorConfig

    ml_g, ml_m = _make_learners(nuisance, seed, lgbm_params)
    np.random.seed(seed)
    data = DoubleMLPanelData(
        df, y_col="y", d_cols="d", id_col="id", t_col="t", x_cols=list(x_cols)
    )
    dml_did = DoubleMLDIDMulti(
        data,
        ml_g=ml_g,
        ml_m=ml_m,
        control_group=control_group,
        gt_combinations="universal",
        ps_processor_config=PSProcessorConfig(
            clipping_threshold=_TRIMMING_THRESHOLD, calibration_method=None
        ),
    )
    dml_did.fit()
    return dml_did


def _short_signals(
    d: np.ndarray,
    y: np.ndarray,
    g_hat: np.ndarray,
    g_hat0: np.ndarray,
    g_hat1: np.ndarray,
    m_hat: np.ndarray,
    p1: float,
    estimand: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Uncentered Neyman-orthogonal signals ``Gamma`` for the short target objects.

    Returns the per-observation signals whose cell means estimate the short target
    ``theta_s``, the residual variance ``sigma2_s`` and the representer second moment
    ``nu2_s`` (functional-of-``p`` form), plus the realized weight ``ell(D, X)``.
    The target signal is the generic weighted-target score of part1 Table
    ``tab:orth_scores_bounds_intro`` for every estimand::

        Gamma_theta = lbar (g1 - g0) + alpha_s(D) (dY - g_D)
                      + (ell1 - ell0) (g1 - g0) (D - p),

    with ``lbar = ell1 p + ell0 (1 - p)`` and constant weights ``ell1, ell0`` at the
    sample-analog shares ``p1 = mean(D)``, ``p0 = 1 - p1``. For the ATT weights
    ``(1/p1, 0)`` this reduces algebraically to the efficient ATT /
    Sant'Anna--Zhao DR-DiD score (Remark ``att_reduction``). ``ell`` has cell mean
    one; :func:`_cell_scores` centers the signals with it.
    """
    ell1, ell0 = {
        "ATE": (1.0, 1.0),
        "ATT": (1.0 / p1, 0.0),
        "ATU": (0.0, 1.0 / (1.0 - p1)),
    }[estimand]
    lbar = ell1 * m_hat + ell0 * (1.0 - m_hat)
    alpha_s = np.where(d == 1.0, lbar / m_hat, -lbar / (1.0 - m_hat))
    gamma_theta = (
        lbar * (g_hat1 - g_hat0)
        + alpha_s * (y - g_hat)
        + (ell1 - ell0) * (g_hat1 - g_hat0) * (d - m_hat)
    )
    gamma_sigma2 = (y - g_hat) ** 2
    gamma_nu2s = short_representer_signal(d, m_hat, p1, estimand)
    ell = d * ell1 + (1.0 - d) * ell0
    return gamma_theta, gamma_sigma2, gamma_nu2s, ell


def cellwise_bounds(
    df: pd.DataFrame,
    sensitivity_df: pd.DataFrame | dict,
    *,
    r2_alpha_source: str,
    level: float = 0.90,
    control_group: str = "never_treated",
    x_cols: tuple[str, ...] = DEFAULT_X_COLS,
    seed: int = 0,
    nuisance: str = "linear",
    lgbm_params: dict | None = None,
    estimand: str | tuple[str, ...] | list[str] = "ATT",
) -> pd.DataFrame:
    """Short target estimates and sensitivity bounds for every DiD cell.

    Fits a single ``DoubleMLDIDMulti`` on the panel as the nuisance provider,
    reads the cross-fitted short nuisances per cell, and forms the short target
    ``theta`` + SE (via :func:`estimand_cell`) and the OVB sensitivity bounds
    (part2 eq. ``ovb_identity_k``).

    Parameters
    ----------
    df : pandas.DataFrame
        Panel from ``make_confounded_did_data(...)`` with ``id, t, d, y`` and
        the ``x_cols`` covariates.
    sensitivity_df : pandas.DataFrame or dict
        Already-normalized per-cell sensitivity inputs: one row per cell keyed
        by ``(g, t_pre, t_eval)`` with columns ``R2_y``, ``rho`` and the
        treatment-side column required by ``r2_alpha_source``. Either one frame
        (applied to every requested estimand) or a mapping ``{estimand: frame}``
        for estimand-specific inputs (the oracle's ``rho``/``mu2`` differ by
        estimand). Use :func:`normalize_sensitivity` to build each frame from
        oracle output or scalars.
    r2_alpha_source : {"from_mu2", "from_r_mu2"}
        Treatment-side route. ``"from_mu2"`` requires a ``mu2`` column and maps
        it through the quasi-Gaussian :func:`calibration.r2_alpha`;
        ``"from_r_mu2"`` requires an ``r_mu2`` column used directly.
    level : float, default 0.90
        Confidence level; ``z = norm.ppf(level)`` is applied one-sidedly to each
        endpoint (equivalently a two-sided ``2*level - 1`` interval).
    control_group : str, default "never_treated"
        Passed to ``DoubleMLDIDMulti``.
    x_cols : tuple of str, default DEFAULT_X_COLS
        Covariate columns for the nuisances.
    seed : int, default 0
        Seeds the cross-fitting split (numpy global RNG) and the learners for
        the determinism contract.
    nuisance : {"linear", "nonlinear"}, default "linear"
        Learner pair for ``g`` and ``m`` (see :func:`_make_learners`).
        ``"linear"`` is correctly specified for DGP1; ``"nonlinear"`` uses
        gradient-boosted learners.
    lgbm_params : dict, optional
        Tuned LightGBM kwargs per role, ``{"ml_g": {...}, "ml_m": {...}}``,
        overlaid on the deterministic base config (determinism keys are always
        re-forced). Only valid with ``nuisance="nonlinear"``.
    estimand : str or sequence of str, default "ATT"
        Target estimand(s) in {"ATE", "ATT", "ATU"} (appendix Table
        ``tab:no_scores_ATE_ATT_ATU``); one ``mu2`` calibrates the treatment
        side coherently across all three. All estimands share the one fit and
        its cross-fitted nuisances; point estimate/SE come from the generic
        weighted-target score (:func:`estimand_cell`). The output is always the
        wide prefixed frame below, regardless of how many estimands are
        requested. **Caveats** (not enforced): a
        cell-level ATE/ATU requires the parallel-trends assumption for *both*
        treatment arms (stronger than the ATT's), and the ATE/ATU
        inverse-propensity representers additionally divide by ``p``, so
        weak-overlap degradation toward ``mu2 = 1/2`` hits both propensity
        tails (not only ``p -> 1`` as for the ATT's odds form) -- cells with a
        small treated share yield large ``nu2_short`` and wide bounds. This is
        a tail/limit statement, not a pointwise ordering: at moderate ``mu2``
        the ATE's ``R2_alpha`` can exceed the ATT's.

    Returns
    -------
    pandas.DataFrame
        One row per cell, sorted by ``(g, t_pre, t_eval)``. The shared columns
        ``g, t_pre, t_eval, delta_t, sigma2, n_obs, ci_method`` appear once;
        every estimand-dependent column carries an ``att_``/``ate_``/``atu_``
        prefix per requested estimand: ``{e}_theta, {e}_se, {e}_nu2_short,
        {e}_s_scale, {e}_r2_alpha, {e}_bias, {e}_theta_lower, {e}_theta_upper,
        {e}_ci_lower, {e}_ci_upper, {e}_std_ci_lower, {e}_std_ci_upper``.
        ``{e}_ci_lower``/``{e}_ci_upper`` are the influence-function
        bound-endpoint CI; ``{e}_std_ci_*`` is the standard CI around the point
        estimate; ``ci_method`` records the route tag.
    """
    return fit_cellwise(
        df,
        sensitivity_df,
        r2_alpha_source=r2_alpha_source,
        level=level,
        control_group=control_group,
        x_cols=x_cols,
        seed=seed,
        nuisance=nuisance,
        lgbm_params=lgbm_params,
        estimand=estimand,
    ).bounds


def estimand_cell(
    y: np.ndarray,
    d: np.ndarray,
    m_hat: np.ndarray,
    g_hat0: np.ndarray,
    g_hat1: np.ndarray,
    *,
    estimand: str,
    r2_y: float,
    rho: float,
    mu2: float | None = None,
    r2_alpha: float | None = None,
    long_clip: tuple[float, float] = _LONG_CLIP,
    floor_positive_delta: bool = True,
) -> dict:
    """Per-cell estimate, scales and orthogonal signals from supplied predictions.

    The estimation body of one DiD cell for one estimand, decoupled from
    ``doubleml``: it takes cross-fitted nuisance predictions directly, so it can be
    looped over estimands in simulations or used with any user-supplied nuisance
    fits. The target estimate is ``theta = mean(Gamma_theta)``, where
    ``Gamma_theta`` is the generic weighted-target score of part1 Table
    ``tab:orth_scores_bounds_intro`` at the sample-analog shares ``p1 = mean(d)``,
    ``p0 = 1 - p1`` (for the ATT it reduces to the Sant'Anna--Zhao DR-DiD score,
    Remark ``att_reduction``). ``se`` is the root mean square of the centered score
    ``Gamma_theta - theta * ell`` over ``sqrt(n)``, where the realized weight
    ``ell`` accounts for the estimated share. The treatment side comes either
    from ``mu2`` through the
    quasi-Gaussian :func:`~did_sensitivity.sensitivity.calibration.r2_alpha` or
    directly as ``r2_alpha`` -- exactly one of the two must be given.

    Parameters
    ----------
    y, d, m_hat, g_hat0, g_hat1 : np.ndarray
        Cell outcome ``dY``, treatment indicator, and cross-fitted short
        propensity / outcome regressions, each shape ``(n,)``. ``m_hat`` is
        clipped to ``[0.01, 0.99]``.
    estimand : {"ATE", "ATT", "ATU"}
        Target estimand (appendix Table ``tab:no_scores_ATE_ATT_ATU``).
    r2_y, rho : float
        Outcome-side sensitivity inputs (carried through to the cell object).
    mu2 : float, optional
        Confounding-strength share in ``[0, 1/2)``; maps to ``R2_alpha`` via the
        quasi-Gaussian calibration.
    r2_alpha : float, optional
        Treatment-side ratio in ``(0, 1]``, used directly.
    long_clip : tuple of float, default ``(0.01, 0.99)``
        Limits of the long propensity, used only with ``mu2`` (see
        :func:`~did_sensitivity.sensitivity.calibration.long_representer_signal`).
    floor_positive_delta : bool, default True
        Whether ``_NU2_LONG_DELTA_FLOOR`` also replaces a positive estimate of
        ``nu2_long - nu2_short`` that lies below it. ``True`` overstates ``C_D``
        at small ``mu2``, which is conservative for bounds and robustness values.
        ``False`` applies the floor only where the estimate is not positive. Use
        it where an overstated ``C_D`` is not conservative, as for implied values
        (:func:`~did_sensitivity.sensitivity.robustness.robustness_values`).

    Returns
    -------
    dict
        ``n_obs, theta, se, sigma2, nu2_short, s_scale, r2_alpha, r2_y, rho``,
        the uncentered signals ``gamma_theta, gamma_sigma2, gamma_nu2s``, the
        realized weight ``ell``, plus the long-moment pair ``nu2_long, gamma_nu2``
        -- the cell object
        consumed by :func:`_assemble_cellwise` and
        :func:`~did_sensitivity.sensitivity.aggregation._assemble_aggregated`.
    """
    estimand = _validate_estimand(estimand)
    if (mu2 is None) == (r2_alpha is None):
        raise ValueError("Provide exactly one of `mu2` or `r2_alpha`.")

    y = np.asarray(y, dtype=float)
    d = np.asarray(d, dtype=float)
    m_hat = np.clip(np.asarray(m_hat, dtype=float), _P_CLIP, 1.0 - _P_CLIP)
    g_hat0 = np.asarray(g_hat0, dtype=float)
    g_hat1 = np.asarray(g_hat1, dtype=float)

    p1 = float(np.mean(d))
    if min(p1, 1.0 - p1) < _P1_MIN:
        raise ValueError(
            f"near-empty treatment arm (p1={p1:.2e}); the target score is undefined."
        )

    g_hat = d * g_hat1 + (1.0 - d) * g_hat0
    sigma2 = float(np.mean((y - g_hat) ** 2))

    gamma_theta, gamma_sigma2, gamma_nu2s, ell = _short_signals(
        d, y, g_hat, g_hat0, g_hat1, m_hat, p1, estimand
    )

    # Both representer scales are propensity functionals, so both use the
    # orthogonal signal rather than a plug-in at m_hat (prop:no_score_R2mu,
    # eq:Gamma_signals_def): nu2_s = E[Gamma_nu2s], nu2(mu) = E[Gamma_nu], and
    # r(mu2) = nu2_s / nu2(mu). At mu2 = 0 the long signal reduces to the short
    # one, so the ratio is exactly 1. nu2_short is floored at _NU2_SHORT_FLOOR
    # (see its definition) -- the orthogonal signal is not sign-constrained and
    # a negative draw would crash s_scale below.
    nu2_short = max(float(np.mean(gamma_nu2s)), _NU2_SHORT_FLOOR)
    s_scale = float(np.sqrt(sigma2 * nu2_short))

    if mu2 is not None:
        gamma_nu2 = long_representer_signal(
            d, m_hat, p1, mu2, estimand=estimand, long_clip=long_clip
        )
        if mu2 == 0.0:
            # long_representer_signal returns short_representer_signal exactly
            # at mu2 = 0 (no confounding), so delta is identically zero by
            # construction -- not an estimated quantity subject to the floor
            # below, which would otherwise corrupt the exact r2a == 1 identity.
            nu2_long = nu2_short
            r2a = 1.0
        else:
            # r <= 1 holds in population (the long representer dominates the
            # short one) but is not enforced by a ratio of two separately
            # estimated orthogonal means: where m_hat is badly misspecified the
            # correction term can overshoot and invert the ratio, or drive it
            # negative. Reconstruct nu2_long from the (floored) nu2_short via
            # the Pythagorean identity nu2 = nu2_s + E[(alpha - alpha_s)^2]
            # instead of clipping the ratio after the fact:
            # nu2_long = nu2_short + max(delta, _NU2_LONG_DELTA_FLOOR) enforces
            # r2a <= 1 by construction, with the delta-floor calibrated so the
            # fully-degenerate fallback lands on the same _R_CLIP[0] this
            # ratio-clip used to fall back to (see _NU2_LONG_DELTA_FLOOR).
            delta = float(np.mean(gamma_nu2)) - nu2_short
            if floor_positive_delta or delta <= 0.0:
                delta = max(delta, _NU2_LONG_DELTA_FLOOR)
            nu2_long = nu2_short + delta
            r2a = float(np.clip(nu2_short / nu2_long, _R_CLIP[0], 1.0))
    else:
        # r2_alpha supplied: the long moment is only identified through it.
        r2a = float(np.clip(r2_alpha, _P_CLIP, 1.0))
        nu2_long = nu2_short / r2a
        gamma_nu2 = gamma_nu2s / r2a

    n_obs = int(len(y))
    theta = float(np.mean(gamma_theta))
    se = float(np.sqrt(np.mean((gamma_theta - theta * ell) ** 2) / n_obs))

    cell = {
        "n_obs": n_obs,
        "theta": theta,
        "se": se,
        "sigma2": sigma2,
        "nu2_short": nu2_short,
        "s_scale": s_scale,
        "r2_alpha": r2a,
        "r2_y": float(r2_y),
        "rho": float(rho),
        "gamma_theta": gamma_theta,
        "gamma_sigma2": gamma_sigma2,
        "gamma_nu2s": gamma_nu2s,
        "ell": ell,
        # Long representer second moment and its orthogonal signal: consumed by
        # the cellwise ratio score psi_r and by its aggregated counterpart.
        "nu2_long": nu2_long,
        "gamma_nu2": gamma_nu2,
    }
    return cell


def _build_cells(
    dml_did,
    sens_by_e: dict[str, pd.DataFrame],
    r2_alpha_source: str,
    *,
    estimands: list[str],
    long_clip: tuple[float, float] = _LONG_CLIP,
) -> dict[str, list[dict]]:
    """Per-cell objects by estimand, each list in ``gt_combinations`` order.

    The single source of the per-cell objects consumed by both the cellwise
    assembly (:func:`_assemble_cellwise`) and the stacked aggregation
    (:func:`~did_sensitivity.sensitivity.aggregation._assemble_aggregated`).
    Extracts each cell's cross-fitted predictions once and calls
    :func:`estimand_cell` per requested estimand with that estimand's
    sensitivity row (``sens_by_e`` from :func:`_sensitivity_by_estimand`),
    tagging each cell object with its ``(g, t_pre, t_eval)`` key and with
    ``unit_idx``, the positions of its units among the sorted unit ids (aligned
    with the cell's rows).
    """
    cells: dict[str, list[dict]] = {e: [] for e in estimands}
    for k_idx, gt in enumerate(dml_did.gt_combinations):
        key = _cell_key(gt)
        pred = _extract_cell_predictions(dml_did, k_idx)
        for e in estimands:
            sens = sens_by_e[e]
            r2_y = float(sens.at[key, "R2_y"])
            rho = float(sens.at[key, "rho"])
            if r2_alpha_source == "from_mu2":
                mu2, r2a = float(sens.at[key, "mu2"]), None
            else:
                mu2, r2a = None, float(sens.at[key, "r_mu2"])
            cell = estimand_cell(
                pred["y"],
                pred["d"],
                pred["m_hat"],
                pred["g_hat0"],
                pred["g_hat1"],
                estimand=e,
                r2_y=r2_y,
                rho=rho,
                mu2=mu2,
                r2_alpha=r2a,
                long_clip=long_clip,
            )
            cell["key"] = key
            cell["unit_idx"] = pred["unit_idx"]
            cells[e].append(cell)
    return cells


def _unit_cohorts(dml_did) -> np.ndarray:
    """Cohort (first treated period, ``inf`` if never) of every unit, sorted by id."""
    data = dml_did._dml_data
    cohort = data.data.groupby(data.id_col)[data.d_cols[0]].first()
    return cohort.reindex(data.id_var_unique).to_numpy(dtype=float)


def _signed_bias(cell: dict) -> float:
    """Signed cellwise bias ``rho sqrt(R2_y) C_D(r) S`` at the cell's inputs."""
    return (
        cell["rho"] * np.sqrt(cell["r2_y"]) * _c_d(cell["r2_alpha"]) * cell["s_scale"]
    )


def _cell_scores(cell: dict) -> tuple[np.ndarray, np.ndarray]:
    """Centered target score and the rho-free bias score of one cell.

    The scores are centered with the realized weight ``ell`` (estimated share).
    The bias score is ``C_Y [C_D(r) psi_S + S C_D'(r) psi_r]`` and is zero where
    the bias is identically zero (``r = 1`` or ``R2_y = 0``).
    """
    ell = cell["ell"]
    psi_theta = cell["gamma_theta"] - cell["theta"] * ell
    r2a = cell["r2_alpha"]
    if r2a >= 1.0 or cell["r2_y"] == 0.0:
        return psi_theta, np.zeros_like(psi_theta)

    sigma2, nu2_short, nu2_long = cell["sigma2"], cell["nu2_short"], cell["nu2_long"]
    s_scale = cell["s_scale"]
    psi_sigma2 = cell["gamma_sigma2"] - sigma2
    psi_nu2s = cell["gamma_nu2s"] - nu2_short * (2.0 * ell - 1.0)
    psi_nu2long = cell["gamma_nu2"] - nu2_long * (2.0 * ell - 1.0)
    psi_r = psi_nu2s / nu2_long - (nu2_short / nu2_long**2) * psi_nu2long
    psi_s = (nu2_short * psi_sigma2 + sigma2 * psi_nu2s) / (2.0 * s_scale)
    # C_D'(r) diverges as r -> 1, so the score uses a clipped ratio.
    r_c = float(np.clip(r2a, *_R_CLIP))
    c_d_prime = -1.0 / (2.0 * r_c**2 * _c_d(r_c))
    psi_bias = np.sqrt(cell["r2_y"]) * (_c_d(r_c) * psi_s + s_scale * c_d_prime * psi_r)
    return psi_theta, psi_bias


def _assemble_cellwise(
    cells: list[dict], *, level: float, r2_alpha_source: str
) -> pd.DataFrame:
    """Cellwise bounds frame from prebuilt cell objects (:func:`_build_cells`)."""
    z = norm.ppf(level)
    rows = []
    for cell in cells:
        key = cell["key"]
        theta = cell["theta"]
        se = cell["se"]
        n = cell["n_obs"]
        sigma2 = cell["sigma2"]
        nu2_short = cell["nu2_short"]
        s_scale = cell["s_scale"]
        r2a = cell["r2_alpha"]
        rho = cell["rho"]

        bias = abs(_signed_bias(cell))
        theta_lower = theta - bias
        theta_upper = theta + bias

        psi_theta, psi_bias = _cell_scores(cell)
        bias_score = abs(rho) * psi_bias
        sd_lower = float(np.sqrt(np.mean((psi_theta - bias_score) ** 2) / n))
        sd_upper = float(np.sqrt(np.mean((psi_theta + bias_score) ** 2) / n))

        rows.append(
            {
                "g": key[0],
                "t_pre": key[1],
                "t_eval": key[2],
                "delta_t": key[2] - key[1],
                "theta": theta,
                "se": se,
                "sigma2": sigma2,
                "nu2_short": nu2_short,
                "s_scale": s_scale,
                "r2_alpha": r2a,
                "bias": bias,
                "theta_lower": theta_lower,
                "theta_upper": theta_upper,
                "ci_lower": theta_lower - z * sd_lower,
                "ci_upper": theta_upper + z * sd_upper,
                "std_ci_lower": theta - z * se,
                "std_ci_upper": theta + z * se,
                "n_obs": int(n),
                "ci_method": _CI_METHOD[r2_alpha_source],
            }
        )

    return pd.DataFrame(rows).sort_values(_CELL_KEYS).reset_index(drop=True)


def _widen_frames(frames: dict[str, pd.DataFrame], shared: list[str]) -> pd.DataFrame:
    """One wide frame: the ``shared`` columns once, all others prefixed per estimand.

    ``frames`` maps estimand name -> per-estimand frame (identical row order and
    shared-column content by construction); block order follows the mapping order.
    """
    out = next(iter(frames.values()))[shared].copy()
    for est, frame in frames.items():
        prefix = est.lower() + "_"
        for col in frame.columns:
            if col not in shared:
                out[prefix + col] = frame[col].to_numpy()
    return out


class CellwiseResult:
    """Result of :func:`fit_cellwise`: cellwise bounds + state for re-aggregation.

    ``bounds`` is the per-cell sensitivity-bounds frame (identical to
    :func:`cellwise_bounds`: shared columns once, estimand-dependent columns
    prefixed). ``estimand`` is the tuple of requested estimands.
    :meth:`aggregate` forms the stacked aggregated bounds for a doubleml
    aggregation scheme, reusing the cached per-cell objects and the fitted model
    -- so a single fit can be re-aggregated (``"eventstudy"``, ``"group"``,
    ``"time"``) repeatedly with no re-fit and no per-cell re-compute.
    """

    def __init__(self, bounds, cells, dml_did, r2_alpha_source, estimands):
        self.bounds = bounds
        self.estimand = tuple(estimands)
        self._cells = cells
        self._dml_did = dml_did
        self._r2_alpha_source = r2_alpha_source
        self._unit_cohort = _unit_cohorts(dml_did)

    def aggregate(self, aggregation: str = "eventstudy", *, level: float = 0.90):
        """Stacked aggregated sensitivity bounds for ``aggregation``.

        Reuses the cached cell objects and fitted ``DoubleMLDIDMulti``; only the
        aggregation weights (``dml_did.aggregate(aggregation)``) and the per-unit
        stacking differ across schemes. Mirrors the shape of ``bounds``: shared
        columns once, estimand-dependent columns prefixed.
        """
        from .aggregation import _SHARED_AGG_COLS, _assemble_aggregated

        frames = {
            e: _assemble_aggregated(
                self._cells[e],
                self._dml_did,
                unit_cohort=self._unit_cohort,
                aggregation=aggregation,
                level=level,
                r2_alpha_source=self._r2_alpha_source,
            )
            for e in self.estimand
        }
        return _widen_frames(frames, _SHARED_AGG_COLS)

    def nuisance_r2(self) -> pd.DataFrame:
        """R2 of the cross-fitted nuisances per cell, rows ordered like ``bounds``.

        ``r2_y_dx`` is the R2 of the outcome regression on ``D`` and ``X``,
        ``r2_d_x`` the R2 of ``X`` for the latent treatment index
        (:func:`~.utils.latent_index_r2`) and ``mcfadden`` the pseudo-R2 of the
        propensity score, which compares learners. Negative values of
        ``r2_y_dx`` and ``mcfadden`` (predictions worse than the cell mean) are
        set to zero per cell, so before any averaging over repetitions;
        ``r2_d_x`` cannot be negative. The population values
        have the same names in :func:`~.oracle.oracle_sensitivity_parameters`.
        """
        rows = []
        for k_idx, gt in enumerate(self._dml_did.gt_combinations):
            pred = _extract_cell_predictions(self._dml_did, k_idx)
            d = pred["d"]
            g_hat = np.where(d == 1.0, pred["g_hat1"], pred["g_hat0"])
            rows.append(
                (
                    *_cell_key(gt),
                    max(r2_score(pred["y"], g_hat), 0.0),
                    latent_index_r2(d, pred["m_hat"]),
                    max(d2_log_loss_score(d, pred["m_hat"]), 0.0),
                )
            )
        out = pd.DataFrame(rows, columns=[*_CELL_KEYS, "r2_y_dx", "r2_d_x", "mcfadden"])
        return out.sort_values(_CELL_KEYS).reset_index(drop=True)


def fit_cellwise(
    df: pd.DataFrame,
    sensitivity_df: pd.DataFrame | dict,
    *,
    r2_alpha_source: str,
    level: float = 0.90,
    control_group: str = "never_treated",
    x_cols: tuple[str, ...] = DEFAULT_X_COLS,
    seed: int = 0,
    nuisance: str = "linear",
    lgbm_params: dict | None = None,
    estimand: str | tuple[str, ...] | list[str] = "ATT",
) -> CellwiseResult:
    """Fit once and return a :class:`CellwiseResult` for cellwise + re-aggregation.

    Fits a single ``DoubleMLDIDMulti`` (learners per ``nuisance``), builds the
    per-cell objects (including the long-representer signal needed for
    aggregation), and assembles the cellwise bounds. The returned object exposes
    ``.bounds`` and ``.aggregate(scheme)``; the latter reuses this one fit for any
    aggregation scheme. Parameters match :func:`cellwise_bounds` (incl. the
    ``estimand`` caveats and the prefixed wide schema documented there).
    """
    _normalize_estimands(estimand)  # reject unsupported estimands before the fit
    dml_did = _fit_did_multi(df, x_cols, control_group, seed, nuisance, lgbm_params)
    return fit_cellwise_from_fit(
        dml_did,
        sensitivity_df,
        r2_alpha_source=r2_alpha_source,
        level=level,
        estimand=estimand,
    )


def fit_cellwise_from_fit(
    dml_did,
    sensitivity_df: pd.DataFrame | dict,
    *,
    r2_alpha_source: str,
    level: float = 0.90,
    estimand: str | tuple[str, ...] | list[str] = "ATT",
    long_clip: tuple[float, float] = _LONG_CLIP,
) -> CellwiseResult:
    """:func:`fit_cellwise` for a model that is already fitted.

    ``dml_did`` is any ``DoubleMLDIDMulti`` fitted with
    ``store_predictions=True``, so custom learners, covariates and control groups
    are possible. ``long_clip`` holds the limits of the long propensity (see
    :func:`estimand_cell`).
    """
    estimands = _normalize_estimands(estimand)
    sens_by_e = _sensitivity_by_estimand(
        sensitivity_df, estimands, dml_did.gt_combinations, r2_alpha_source
    )
    cells = _build_cells(
        dml_did, sens_by_e, r2_alpha_source, estimands=estimands, long_clip=long_clip
    )
    frames = {
        e: _assemble_cellwise(cells[e], level=level, r2_alpha_source=r2_alpha_source)
        for e in estimands
    }
    bounds = _widen_frames(frames, _SHARED_CELL_COLS)
    return CellwiseResult(bounds, cells, dml_did, r2_alpha_source, estimands)
