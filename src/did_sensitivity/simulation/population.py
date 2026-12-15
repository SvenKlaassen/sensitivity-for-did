"""Population targets of the coverage study, computed once on a large draw.

Coverage is measured against *population* quantities, not against anything the
repetition panels can see: the true cell target ``theta_k`` per estimand, and the
aggregation weights that turn cell targets into event-study (or group/time)
targets. Both are functions of the DGP and the control-group choice alone, so
they are produced once by ``scripts/compute_oracle_params.py`` on its large draw,
committed under ``results/oracle/`` next to the oracle sensitivity parameters,
and merely *read* by the coverage harness -- which therefore draws no population
sample of its own.

The two frames are deliberately kept separate and un-multiplied: the weights are
estimand-independent while the targets are per-estimand, so the aggregated target
``sum_k w_k theta_k`` is formed by the consumer rather than stored redundantly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..dgps import counterfactual_ite
from ..sensitivity.cellwise import _cell_key, _fit_did_multi
from ..sensitivity.utils import cell_membership

__all__ = ["aggregation_structure", "true_cell_effects"]


def true_cell_effects(
    df: pd.DataFrame,
    estimands: list[str],
    cells: list[tuple[float, float, float]],
    control_group: str = "never_treated",
) -> pd.DataFrame:
    """Population cell targets, long over cells x estimands.

    The cell-k contrast is "adopt at g vs never treated" on the cell population
    (cohort g + its eligible controls, :func:`cell_membership`), so the unit
    effect is :func:`counterfactual_ite` -- defined for the controls too, where
    the stored ``y1 - y0`` is identically zero. ATT averages it over the cohort-g
    units (identical to the ``y1 - y0`` mean), ATE over the cell population, ATU
    over the controls.

    ``control_group`` therefore changes *who is averaged over*, not what is
    averaged: the contrast stays "adopt at g vs never adopt" for every unit.
    ATT is exactly invariant. ATE and ATU shift, because under
    ``"not_yet_treated"`` the control set is the units untreated at
    ``max(t_eval, g)`` -- cell-specific, and shrinking as that period grows.
    In this DGP the shift is small (order 1%): the unit effect depends on the
    unit only through ``0.1 * X1``, so reweighting the control set moves the
    average only through its ``X1`` composition.

    ``theta`` depends on the cell only through ``(g, t_eval)`` under either
    control group (the not-yet-treated set is a function of ``max(t_eval, g)``);
    ``t_pre`` is carried so the frame shares the oracle table's key schema (in
    the Callaway--Sant'Anna grid each ``(g, t_eval)`` occurs exactly once, so
    this duplicates nothing).

    Returns
    -------
    pd.DataFrame
        Columns ``g, t_pre, t_eval, estimand, theta``, cells in the order given.
    """
    static = df[df["t"] == df["t"].min()]
    d = static["d"].to_numpy()
    x1 = static["X1"].to_numpy()

    rows = []
    for g, t_pre, t_eval in cells:
        ite = counterfactual_ite(x1, g, t_eval)
        treated, control = cell_membership(d, g, t_eval, control_group)
        sel = {"ATT": treated, "ATE": treated | control, "ATU": control}
        for e in estimands:
            rows.append(
                {
                    "g": float(g),
                    "t_pre": float(t_pre),
                    "t_eval": float(t_eval),
                    "estimand": e,
                    "theta": float(ite[sel[e]].mean()),
                }
            )
    return pd.DataFrame(rows)


def aggregation_structure(
    df: pd.DataFrame,
    x_cols: tuple[str, ...],
    control_group: str,
    seed: int,
    aggregation: str,
) -> pd.DataFrame:
    """doubleml's aggregation weights over cells, long over aggregation units.

    Only the aggregation *structure* is read here -- never this fit's nuisance
    estimates -- and that structure is data-driven (group-time membership
    shares), so the fit uses the ``"constant"`` dummy learners (mean/prior, no
    real fitting) rather than any scenario's ``nuisance``: weights, names and
    gt-combinations are byte-identical either way, and this avoids a full
    tuned-booster fit on the large draw.

    Returns
    -------
    pd.DataFrame
        Columns ``order, aggregation, g, t_pre, t_eval, weight``. ``order``
        preserves doubleml's ``aggregation_names`` sequence, which the coverage
        harness reindexes each repetition's aggregated frame onto.
    """
    dml = _fit_did_multi(df, x_cols, control_group, seed, "constant")
    agg = dml.aggregate(aggregation)
    weights = np.asarray(agg.aggregation_weights, dtype=float)
    names = list(agg.aggregation_names)
    gt_keys = [_cell_key(gt) for gt in dml.gt_combinations]

    rows = []
    for i, name in enumerate(names):
        for (g, t_pre, t_eval), weight in zip(gt_keys, weights[i], strict=True):
            rows.append(
                {
                    "order": i,
                    "aggregation": name,
                    "g": g,
                    "t_pre": t_pre,
                    "t_eval": t_eval,
                    "weight": float(weight),
                }
            )
    return pd.DataFrame(rows)
