"""Robustness values ``RV_mu`` / ``RVa_mu`` (paper Section ``sec:app_dobkin``).

``rv_mu`` is the smallest common value ``x`` of ``mu2`` and ``R2_y`` in
``[0, WEAK_OVERLAP_THRESHOLD)`` at which the sensitivity bound facing a null value
``H0`` reaches it, and ``rva_mu`` the one for the one-sided ``level`` confidence
bound. The paper states both for ``H0 = 0``; other null values give the equivalent
confounding strength of the covariates (Appendix ``subsec:appdx_dobkin_learners``).

Each candidate ``x`` is evaluated with the existing functions
:func:`~did_sensitivity.sensitivity.cellwise.estimand_cell`,
:func:`~did_sensitivity.sensitivity.cellwise._assemble_cellwise` and
:func:`~did_sensitivity.sensitivity.aggregation._assemble_aggregated`, so there is
no separate bound or aggregation formula here. If no crossing exists below
``WEAK_OVERLAP_THRESHOLD``, the limit of the calibration's domain, that threshold
is reported and nothing is extrapolated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .aggregation import _assemble_aggregated
from .calibration import _LONG_CLIP, WEAK_OVERLAP_THRESHOLD
from .cellwise import (
    _assemble_cellwise,
    _cell_key,
    _unit_cohorts,
    estimand_cell,
)

__all__ = ["aggregated_robustness_values", "robustness_value_cell", "robustness_values"]

# Keeps the search strictly inside [0, WEAK_OVERLAP_THRESHOLD): mu2 must be < the
# threshold (estimand_cell/long_representer_signal are not evaluated at it).
_MU2_EPS = 1e-9
_HI = WEAK_OVERLAP_THRESHOLD * (1.0 - _MU2_EPS)


def _bound_at_x(
    y,
    d,
    m_hat,
    g_hat0,
    g_hat1,
    key,
    x,
    *,
    estimand,
    rho,
    level,
    long_clip=_LONG_CLIP,
    floor_positive_delta=True,
):
    """One cellwise bound row (``_assemble_cellwise`` schema) at ``mu2 = R2_y = x``."""
    cell = estimand_cell(
        y,
        d,
        m_hat,
        g_hat0,
        g_hat1,
        estimand=estimand,
        r2_y=x,
        rho=rho,
        mu2=x,
        long_clip=long_clip,
        floor_positive_delta=floor_positive_delta,
    )
    cell["key"] = key
    return _assemble_cellwise([cell], level=level, r2_alpha_source="from_mu2").iloc[0]


def _find_root(
    row0, rowhi, row_at, col: str, H0: float, *, positive_side: bool
) -> float:
    """Smallest ``x`` in ``[0, _HI]`` with ``row_at(x)[col] == H0``, else the ceiling.

    ``row0``/``rowhi`` are the already-computed endpoint rows at ``x=0``/``x=_HI``
    (shared across the ``rv_mu``/``rva_mu`` calls of one cell or aggregation unit);
    ``row_at`` recomputes a fresh row for an arbitrary ``x`` inside the bisection.
    ``positive_side=True`` means the column starts (weakly) above ``H0`` at
    ``x=0`` and decreases toward it as ``x`` grows (``theta_s > H0``);
    ``False`` is the mirror image. The point bound always starts strictly on
    its expected side (bias is 0 at ``x=0``), but the CI bound can already have
    crossed ``H0`` at ``x=0`` -- a point estimate not yet significant at
    ``level`` even absent any posited confounding -- in which case no
    confounding is needed and the robustness value is 0.
    """
    f0 = float(row0[col]) - H0
    if (f0 <= 0) if positive_side else (f0 >= 0):
        return 0.0
    fhi = float(rowhi[col]) - H0
    if (fhi > 0) if positive_side else (fhi < 0):
        return WEAK_OVERLAP_THRESHOLD
    return float(brentq(lambda x: float(row_at(x)[col]) - H0, 0.0, _HI))


def robustness_value_cell(
    y: np.ndarray,
    d: np.ndarray,
    m_hat: np.ndarray,
    g_hat0: np.ndarray,
    g_hat1: np.ndarray,
    *,
    estimand: str,
    rho: float,
    level: float = 0.90,
    H0: float = 0.0,
    long_clip: tuple[float, float] = _LONG_CLIP,
    floor_positive_delta: bool = True,
) -> dict[str, float]:
    """``RV_mu`` and ``RVa_mu`` for one cell's cross-fitted predictions.

    ``y, d, m_hat, g_hat0, g_hat1`` are one cell's raw cross-fitted predictions
    (:func:`~did_sensitivity.sensitivity.cellwise._extract_cell_predictions` /
    ``did_sensitivity.application.extract_cell_diagnostics``'s output). ``rho``
    is fixed at the analyst's posited value (the worst case ``|rho|=1`` by
    convention). ``H0`` is the posited null hypothesis value for ``theta``
    (``0`` in the paper). ``long_clip`` holds the limits of
    the long propensity and ``floor_positive_delta`` the use of the delta floor
    (both :func:`~did_sensitivity.sensitivity.cellwise.estimand_cell`).
    Returns ``{"theta", "rv_mu", "rva_mu"}``; ``theta`` is the short point estimate,
    independent of ``x``.
    """
    key = (0.0, 0.0, 0.0)  # placeholder; discarded, only theta/theta_*/ci_* are read

    def row(x: float):
        return _bound_at_x(
            y,
            d,
            m_hat,
            g_hat0,
            g_hat1,
            key,
            x,
            estimand=estimand,
            rho=rho,
            level=level,
            long_clip=long_clip,
            floor_positive_delta=floor_positive_delta,
        )

    row0, rowhi = row(0.0), row(_HI)
    theta_s = float(row0["theta"])
    if theta_s == H0:
        return {"theta": theta_s, "rv_mu": 0.0, "rva_mu": 0.0}

    positive_side = theta_s > H0
    side = "theta_lower" if positive_side else "theta_upper"
    ci_side = "ci_lower" if positive_side else "ci_upper"
    return {
        "theta": theta_s,
        "rv_mu": _find_root(row0, rowhi, row, side, H0, positive_side=positive_side),
        "rva_mu": _find_root(
            row0, rowhi, row, ci_side, H0, positive_side=positive_side
        ),
    }


def robustness_values(
    cell_diagnostics: list[dict[str, np.ndarray]],
    gt_combinations: list[tuple],
    *,
    estimand: str = "ATT",
    rho: float | np.ndarray = 1.0,
    level: float = 0.90,
    H0: float | np.ndarray = 0.0,
    long_clip: tuple[float, float] = _LONG_CLIP,
    floor_positive_delta: bool = True,
) -> pd.DataFrame:
    """``RV_mu``/``RVa_mu`` for every cell -- one row per ``(g, t_pre, t_eval)``.

    ``cell_diagnostics`` is the per-cell ``{"y", "d", "m_hat", "g_hat0",
    "g_hat1"}`` prediction dict, aligned to ``gt_combinations``. ``rho`` is a
    scalar broadcast to every cell or an array aligned to ``gt_combinations``.
    ``H0`` is the posited null hypothesis value for ``theta`` (``0`` in the
    paper), also a scalar or an aligned array. ``long_clip``
    and ``floor_positive_delta`` as in :func:`robustness_value_cell`.

    Equivalent confounding strength of the covariates (appendix2-dobkin
    ``subsec:appdx_dobkin_learners``): with the predictions of a fit without
    covariates, ``H0`` equal to the estimates with covariates, ``rho=1`` and
    ``floor_positive_delta=False``, ``rv_mu`` is the common value of ``mu2`` and
    ``R2_y`` at which the bias bound equals the change of the estimate due to the
    covariates.
    """
    n_cells = (len(gt_combinations),)
    rho_arr = np.broadcast_to(np.asarray(rho, dtype=float), n_cells)
    h0_arr = np.broadcast_to(np.asarray(H0, dtype=float), n_cells)
    rows = []
    for gt, diag, r, h0 in zip(
        gt_combinations, cell_diagnostics, rho_arr, h0_arr, strict=True
    ):
        res = robustness_value_cell(
            diag["y"],
            diag["d"],
            diag["m_hat"],
            diag["g_hat0"],
            diag["g_hat1"],
            estimand=estimand,
            rho=float(r),
            level=level,
            H0=float(h0),
            long_clip=long_clip,
            floor_positive_delta=floor_positive_delta,
        )
        g, t_pre, t_eval = _cell_key(gt)
        rows.append({"g": g, "t_pre": t_pre, "t_eval": t_eval, **res})
    return pd.DataFrame(rows)


def aggregated_robustness_values(
    cell_diagnostics: list[dict[str, np.ndarray]],
    gt_combinations: list[tuple],
    dml_did_for_aggregation,
    *,
    aggregation: str = "eventstudy",
    estimand: str = "ATT",
    rho: float | np.ndarray = 1.0,
    level: float = 0.90,
    H0: float | np.ndarray = 0.0,
    long_clip: tuple[float, float] = _LONG_CLIP,
    floor_positive_delta: bool = True,
) -> pd.DataFrame:
    """``RV_mu,agg``/``RVa_mu,agg`` for every aggregation unit.

    Posits a *common* ``mu2_k = R2_y,k = x`` at every cell and searches for the
    root of the resulting *aggregated* bound (paper eq. ``endp_agg_cellwise``), the
    one :func:`~did_sensitivity.sensitivity.aggregation.aggregated_bounds` computes
    for these inputs. ``dml_did_for_aggregation`` supplies the
    aggregation weights via ``.aggregate(aggregation)``. ``H0``
    is the posited null hypothesis value for ``theta_agg`` (``0`` in the
    paper), a scalar or an array aligned to the aggregation units
    in the order of ``dml_did_for_aggregation.aggregate(aggregation)``.
    ``long_clip`` and ``floor_positive_delta`` as in :func:`robustness_value_cell`,
    and the equivalent confounding strength of the covariates as in
    :func:`robustness_values`.

    Every entry of ``cell_diagnostics`` must carry ``unit_idx`` (the cell's unit
    positions, row-aligned; ``_extract_cell_predictions`` and
    ``extract_cell_diagnostics`` provide it), since the aggregated CI is built
    from unit-level scores.

    The root search assumes the bound endpoint facing ``H0`` moves monotonically
    toward it as ``x`` grows. With the aggregate bias ``sum_k w_k B_k`` this holds
    when all ``rho_k`` share a sign (e.g. the default ``rho=1``); with mixed signs
    the cellwise biases can cancel and the result should be checked.
    """
    keys = [_cell_key(gt) for gt in gt_combinations]
    rho_arr = np.broadcast_to(
        np.asarray(rho, dtype=float), (len(gt_combinations),)
    ).tolist()
    for key, diag in zip(keys, cell_diagnostics, strict=True):
        if "unit_idx" not in diag:
            raise KeyError(
                f"cell {key}: diagnostics need 'unit_idx' for unit-level aggregation; "
                "build them with _extract_cell_predictions / extract_cell_diagnostics."
            )
    unit_cohort = _unit_cohorts(dml_did_for_aggregation)

    def agg_frame(x: float) -> pd.DataFrame:
        cells = []
        for diag, r, key in zip(cell_diagnostics, rho_arr, keys, strict=True):
            cell = estimand_cell(
                diag["y"],
                diag["d"],
                diag["m_hat"],
                diag["g_hat0"],
                diag["g_hat1"],
                estimand=estimand,
                r2_y=x,
                rho=r,
                mu2=x,
                long_clip=long_clip,
                floor_positive_delta=floor_positive_delta,
            )
            cell["key"] = key
            cell["unit_idx"] = np.asarray(diag["unit_idx"])
            cells.append(cell)
        return _assemble_aggregated(
            cells,
            dml_did_for_aggregation,
            unit_cohort=unit_cohort,
            aggregation=aggregation,
            level=level,
            r2_alpha_source="from_mu2",
        ).set_index("aggregation")

    frame0, framehi = agg_frame(0.0), agg_frame(_HI)
    h0_arr = np.broadcast_to(np.asarray(H0, dtype=float), (len(frame0),)).tolist()
    rows = []
    for name, h0 in zip(frame0.index, h0_arr, strict=True):
        theta_s = float(frame0.loc[name, "theta"])
        if theta_s == h0:
            rows.append(
                {
                    "aggregation": name,
                    "theta": theta_s,
                    "rv_mu_agg": 0.0,
                    "rva_mu_agg": 0.0,
                }
            )
            continue

        positive_side = theta_s > h0
        side = "theta_lower" if positive_side else "theta_upper"
        ci_side = "ci_lower" if positive_side else "ci_upper"

        def row_at(x: float, name=name):
            return agg_frame(x).loc[name]

        rows.append(
            {
                "aggregation": name,
                "theta": theta_s,
                "rv_mu_agg": _find_root(
                    frame0.loc[name],
                    framehi.loc[name],
                    row_at,
                    side,
                    h0,
                    positive_side=positive_side,
                ),
                "rva_mu_agg": _find_root(
                    frame0.loc[name],
                    framehi.loc[name],
                    row_at,
                    ci_side,
                    h0,
                    positive_side=positive_side,
                ),
            }
        )
    return pd.DataFrame(rows)
