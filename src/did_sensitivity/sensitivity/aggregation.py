"""Stacked aggregation of cellwise sensitivity bounds.

Aggregated DiD estimands -- event-study profiles, an overall effect, or subgroup
effects -- are weighted averages ``theta_agg = sum_k w_k theta_k`` of the cellwise
short targets. The stacking construction of part2 (§``subsec:agg-effects``) recasts
the aggregate as a single binary-treatment problem in an augmented dataset where an
auxiliary index ``K`` with ``P(K = k) = w_k`` selects a cell, so the same OVB
sensitivity framework applies at the aggregate level.

The weights ``w_k`` are doubleml's aggregation weights: cohort shares normalized
within the aggregation unit (eventstudy/time) or equal weights within a cohort
(group).

The aggregate bias is the weighted sum ``B_agg = sum_k w_k B_k`` of the signed
cellwise biases ``B_k = rho_k sqrt(R2_Y,k) C_D(r_k) S_k``, with
``C_D(r) = sqrt((1 - r) / r)``, and the bound endpoints are ``theta_agg +/- |B_agg|``.
Reported as diagnostics are the aggregate scale ``S_agg = sqrt(sigma2_agg,s
nu2_agg,s)``, with ``sigma2_agg,s = sum_k w_k sigma2_s,k`` and ``nu2_agg,s = sum_k w_k
nu2_s,k``, and the aggregate confounding strengths: ``R2_Y,agg``, the arithmetic mean
of the ``R2_Y,k`` with weights ``w_k sigma2_s,k``; ``r_agg = nu2_agg,s / nu2_agg``
with ``nu2_agg = sum_k w_k nu2_s,k / r_k``, the harmonic mean of the ``r_k`` with
weights ``w_k nu2_s,k``; and ``rho_agg``, defined by
``B_agg = rho_agg sqrt(R2_Y,agg) C_D(r_agg) S_agg``, which satisfies
``|rho_agg| <= max_k |rho_k|``.

Inference is over units. A unit belongs to several cells, so its score sums, over the
cells of the aggregate, ``w_k`` times its share-centered cellwise score scaled by
``n / n_k`` (zero outside the cell). Variances are second moments of these unit
scores over all ``n`` units, which includes the covariance between the cells of a
unit. The eventstudy and time weights are sample cohort shares, normalized within
the aggregate; their sampling variation adds to the score of ``sum_k w_k
vartheta_k`` (the target or ``B_agg``) the term ``sum_k (vartheta_k - sum_j w_j
vartheta_j) (1{G = g_k} - varpi_g_k) / sum_j varpi_g_j``, with ``varpi`` the cohort
shares. The term vanishes for the fixed weights of a group aggregate. The endpoint
scores add the bias score with the sign of ``B_agg``. If the nonzero cellwise biases
have both signs and ``|B_agg|`` is within ``sqrt(log n)`` standard errors of zero,
that sign is unreliable and both endpoints use the larger of the two sign-free
variances (``sign_free``).

``aggregated_bounds`` is a thin wrapper over
:func:`~did_sensitivity.sensitivity.cellwise.fit_cellwise`: it fits once and calls
``.aggregate(...)``. The aggregation body lives in :func:`_assemble_aggregated`, which
consumes the prebuilt per-cell objects (``_build_cells``) and the fitted model, so a
single fit can be re-aggregated across schemes (``"eventstudy"``/``"group"``/``"time"``)
with no re-fit and no per-cell re-compute. Same ``normalize_sensitivity`` input
contract, one-sided ``z = norm.ppf(level)`` convention, and ``ci_method`` route tags as
the cellwise path. Robustness values (RV/RVa) are a separate feature ported in a later
step.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..dgps import DEFAULT_X_COLS
from .cellwise import _CI_METHOD, _c_d, _cell_scores, _signed_bias, fit_cellwise

__all__ = ["aggregated_bounds"]

# Estimand-independent columns of the aggregated frame: repeated once (unprefixed)
# in a multi-estimand wide frame, with all other columns prefixed per estimand.
# sigma2_agg and r2_y_agg depend only on the outcome side and the weights.
_SHARED_AGG_COLS = ["aggregation", "sigma2_agg", "r2_y_agg", "n_obs", "ci_method"]


def aggregated_bounds(
    df: pd.DataFrame,
    sensitivity_df: pd.DataFrame | dict,
    *,
    r2_alpha_source: str,
    aggregation: str = "eventstudy",
    level: float = 0.90,
    control_group: str = "never_treated",
    x_cols: tuple[str, ...] = DEFAULT_X_COLS,
    seed: int = 0,
    nuisance: str = "linear",
    lgbm_params: dict | None = None,
    estimand: str | tuple[str, ...] | list[str] = "ATT",
) -> pd.DataFrame:
    """Stacked sensitivity bounds for aggregated DiD estimands.

    Fits a single ``DoubleMLDIDMulti`` (learners per ``nuisance``), reads doubleml's own
    aggregation weights ``w_k`` for the requested ``aggregation``, and forms the
    aggregated point estimate ``theta_agg = sum_k w_k theta_k``, the OVB sensitivity
    bounds and the influence-function confidence intervals for each aggregation
    unit by stacking the cellwise objects (part2 eqs ``agg_second_moments``,
    ``RY_agg``, ``Ralpha_agg``, ``rho_agg_cellwise``; appendix Table
    ``tab:orth_scores_bounds_agg``).

    Parameters
    ----------
    df : pandas.DataFrame
        Panel from ``make_confounded_did_data(...)`` (``id, t, d, y`` + ``x_cols``).
    sensitivity_df : pandas.DataFrame or dict
        Per-cell sensitivity inputs keyed by ``(g, t_pre, t_eval)`` with ``R2_y``,
        ``rho`` and the treatment-side column for ``r2_alpha_source``; one frame
        broadcast to every estimand or a mapping ``{estimand: frame}`` (as in
        :func:`~did_sensitivity.sensitivity.cellwise.cellwise_bounds`). Build each
        frame with :func:`~did_sensitivity.sensitivity.cellwise.normalize_sensitivity`.
    r2_alpha_source : {"from_mu2", "from_r_mu2"}
        Treatment-side route, as in
        :func:`~did_sensitivity.sensitivity.cellwise.cellwise_bounds`.
    aggregation : str, default "eventstudy"
        Passed to ``dml_did.aggregate``; ``"eventstudy"``, ``"group"`` or ``"time"``.
    level : float, default 0.90
        Confidence level; ``z = norm.ppf(level)`` applied one-sidedly per endpoint.
    control_group : str, default "never_treated"
        Passed to ``DoubleMLDIDMulti``.
    x_cols : tuple of str, default DEFAULT_X_COLS
        Covariate columns for the nuisances.
    seed : int, default 0
        Seeds the cross-fitting split and learners (determinism contract).
    nuisance : {"linear", "nonlinear"}, default "linear"
        Learner pair for ``g`` and ``m``, forwarded to :func:`fit_cellwise`.
    lgbm_params : dict, optional
        Tuned LightGBM kwargs per role, forwarded to :func:`fit_cellwise`
        (only valid with ``nuisance="nonlinear"``).
    estimand : str or sequence of str, default "ATT"
        Target estimand(s), forwarded to :func:`fit_cellwise` (see the caveats and
        prefixed wide schema documented on
        :func:`~did_sensitivity.sensitivity.cellwise.cellwise_bounds`). doubleml's
        aggregation weights ``w_k`` are estimand-independent group-membership
        shares (``P(K = k) = w_k`` in the stacking construction) and are reused
        for every estimand; the aggregated point estimate is always the
        self-aggregate ``theta_agg = sum_k w_k theta_s,k`` of the cellwise
        estimates.

    Returns
    -------
    pandas.DataFrame
        One row per aggregation unit. The shared columns ``aggregation,
        sigma2_agg, r2_y_agg, n_obs, ci_method`` appear once; every
        estimand-dependent column carries an ``att_``/``ate_``/``atu_`` prefix
        per requested estimand: ``{e}_theta, {e}_nu2_agg, {e}_s_scale_agg,
        {e}_r2_alpha_agg, {e}_rho_agg, {e}_bias, {e}_bias_tstat, {e}_sign_free,
        {e}_theta_lower, {e}_theta_upper, {e}_ci_lower, {e}_ci_upper,
        {e}_std_ci_lower, {e}_std_ci_upper``. ``{e}_ci_lower``/``{e}_ci_upper``
        are the unit-level bound-endpoint CI; ``{e}_std_ci_*`` is the standard
        CI around the point estimate from the unit-level target score;
        ``{e}_bias_tstat`` is ``|B_agg|`` over its standard error;
        ``{e}_sign_free`` flags endpoints that use the sign-free variance; ``n_obs``
        counts the units in the aggregate's cells; ``ci_method`` records the
        treatment-side route tag.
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
    ).aggregate(aggregation, level=level)


def _to_units(values: np.ndarray, unit_idx: np.ndarray, n: int) -> np.ndarray:
    """A cell's per-row values as a per-unit vector, scaled by ``n / n_k``.

    Units outside the cell get zero, so the vector averages over all ``n`` units.
    """
    out = np.zeros(n)
    out[unit_idx] = values * (n / len(unit_idx))
    return out


def _weight_term(
    values: np.ndarray,
    cohorts: list[float],
    w: np.ndarray,
    unit_cohort: np.ndarray,
    varpi: dict[float, float],
) -> np.ndarray:
    """Unit score of the estimated weights in ``sum_k w_k values_k``.

    The weights ``w`` are proportional to the sample shares ``varpi`` of the cells'
    cohorts, so each unit adds ``sum_k (values_k - sum_j w_j values_j)
    (1{G = g_k} - varpi_g_k) / sum_j varpi_g_j``.
    """
    centered = values - w @ values
    out = np.zeros(len(unit_cohort))
    for v, g in zip(centered, cohorts):
        out += v * ((unit_cohort == g) - varpi[g])
    return out / sum(varpi[g] for g in cohorts)


def _assemble_aggregated(
    cells: list[dict],
    dml_did,
    *,
    unit_cohort: np.ndarray,
    aggregation: str,
    level: float,
    r2_alpha_source: str,
) -> pd.DataFrame:
    """Stacked aggregated sensitivity bounds from prebuilt cell objects (one estimand).

    The aggregation body of :func:`aggregated_bounds`, split out so a fitted model
    plus its per-cell objects (from
    :func:`~did_sensitivity.sensitivity.cellwise.fit_cellwise`) can be re-aggregated
    across schemes with no re-fit and no per-cell re-compute. ``cells`` is one
    estimand's list, aligned to ``dml_did.gt_combinations``. ``unit_cohort`` holds
    the cohort of every unit, so its length is the number of units ``n``.
    The fitted model supplies only the aggregation weights and unit names.
    """
    z = norm.ppf(level)
    n_units = len(unit_cohort)
    kappa = np.sqrt(np.log(n_units))

    agg = dml_did.aggregate(aggregation)
    weights = np.asarray(agg.aggregation_weights, dtype=float)  # (n_agg, n_cells)
    names = list(agg.aggregation_names)

    # Per cell: the signed bias B_k and the unit-level target and bias scores.
    signed_bias, unit_theta, unit_bias = [], [], []
    for c in cells:
        psi_theta, psi_bias = _cell_scores(c)
        signed_bias.append(_signed_bias(c))
        unit_theta.append(_to_units(psi_theta, c["unit_idx"], n_units))
        unit_bias.append(_to_units(c["rho"] * psi_bias, c["unit_idx"], n_units))
    signed_bias = np.array(signed_bias)
    theta_k = np.array([c["theta"] for c in cells])
    cohort_k = [c["key"][0] for c in cells]
    varpi = {g: float(np.mean(unit_cohort == g)) for g in set(cohort_k)}

    rows = []
    for a_idx, name in enumerate(names):
        w = weights[a_idx]
        active = np.flatnonzero(w != 0.0)

        # The weights must be the cohort shares normalized within the aggregate
        # (equal weights for a single cohort); only then is the weight term valid.
        cohorts = [cohort_k[k] for k in active]
        zeta = w[active] / np.array([varpi[g] for g in cohorts])
        if not np.allclose(zeta, zeta[0], rtol=1e-12, atol=0.0):
            raise ValueError(
                f"{aggregation!r} weights of {name!r} are not proportional to the "
                "cohort shares."
            )

        # The aggregated bias is the weighted sum of the signed cellwise biases.
        b_agg = float(sum(w[k] * signed_bias[k] for k in active))

        # Aggregate scale and confounding strengths (diagnostics): the outcome side
        # an arithmetic mean, the treatment side a harmonic mean, and rho_agg such
        # that b_agg = rho_agg sqrt(r2_y_agg) C_D(r_agg) s_scale_agg.
        sigma2_agg = float(sum(w[k] * cells[k]["sigma2"] for k in active))
        nu2s_agg = float(sum(w[k] * cells[k]["nu2_short"] for k in active))
        nu2_agg = float(
            sum(w[k] * cells[k]["nu2_short"] / cells[k]["r2_alpha"] for k in active)
        )
        s_scale_agg = float(np.sqrt(sigma2_agg * nu2s_agg))
        r2_y_agg = (
            float(sum(w[k] * cells[k]["sigma2"] * cells[k]["r2_y"] for k in active))
            / sigma2_agg
        )
        r_agg = nu2s_agg / nu2_agg
        envelope = np.sqrt(r2_y_agg) * _c_d(r_agg) * s_scale_agg
        rho_agg = b_agg / envelope if envelope > 0 else 0.0

        theta_agg = float(sum(w[k] * cells[k]["theta"] for k in active))
        bias = abs(b_agg)
        theta_lower = theta_agg - bias
        theta_upper = theta_agg + bias

        # Unit-level scores of the short target and of B_agg, averaged over all units;
        # weights that vary with the cohort shares add their estimation term.
        psi_theta = np.zeros(n_units)
        psi_bias = np.zeros(n_units)
        for k in active:
            psi_theta += w[k] * unit_theta[k]
            psi_bias += w[k] * unit_bias[k]
        if len(set(cohorts)) > 1:
            args = (cohorts, w[active], unit_cohort, varpi)
            psi_theta += _weight_term(theta_k[active], *args)
            psi_bias += _weight_term(signed_bias[active], *args)
        se_std = float(np.sqrt(np.mean(psi_theta**2) / n_units))
        se_bias = float(np.sqrt(np.mean(psi_bias**2) / n_units))
        bias_tstat = bias / se_bias if se_bias > 0 else np.nan

        # Endpoint variances. The sign of B_agg selects the endpoint scores; it is
        # used when the nonzero cellwise biases share a sign or |B_agg| is large
        # relative to its SE. Otherwise both endpoints take the larger sign-free
        # variance.
        signs = {np.sign(cells[k]["rho"]) for k in active if signed_bias[k] != 0.0}
        sign_free = len(signs) > 1 and not bias_tstat > kappa
        if not sign_free:
            s = np.sign(b_agg)
            v_lower = np.mean((psi_theta - s * psi_bias) ** 2)
            v_upper = np.mean((psi_theta + s * psi_bias) ** 2)
        else:
            v_lower = v_upper = max(
                np.mean((psi_theta - psi_bias) ** 2),
                np.mean((psi_theta + psi_bias) ** 2),
            )
        sd_lower = float(np.sqrt(v_lower / n_units))
        sd_upper = float(np.sqrt(v_upper / n_units))
        std_ci_lower = theta_agg - z * se_std
        std_ci_upper = theta_agg + z * se_std
        n_obs = np.unique(np.concatenate([cells[k]["unit_idx"] for k in active])).size

        rows.append(
            {
                "aggregation": name,
                "theta": theta_agg,
                "sigma2_agg": sigma2_agg,
                "nu2_agg": nu2s_agg,
                "s_scale_agg": s_scale_agg,
                "r2_y_agg": r2_y_agg,
                "r2_alpha_agg": r_agg,
                "rho_agg": rho_agg,
                "bias": bias,
                "bias_tstat": bias_tstat,
                "sign_free": sign_free,
                "theta_lower": theta_lower,
                "theta_upper": theta_upper,
                "ci_lower": theta_lower - z * sd_lower,
                "ci_upper": theta_upper + z * sd_upper,
                "std_ci_lower": std_ci_lower,
                "std_ci_upper": std_ci_upper,
                "n_obs": int(n_obs),
                "ci_method": _CI_METHOD[r2_alpha_source],
            }
        )

    return pd.DataFrame(rows)
