"""Estimand weights ``ell(1, X)``, ``ell(0, X)`` for weighted average treatment effects.

Each builder returns the per-observation weight arrays for one estimand, aligned to
a sample of short propensities ``p_short``. They feed ``ipw_representer`` in
``calibration`` to form the Riesz representer; nothing here assumes a particular
representer shape beyond the weights themselves.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "weights_ate",
    "weights_att",
    "weights_atu",
    "weights_gate",
]


def weights_ate(p_short: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ATE weights: ``ell(1, X) = ell(0, X) = 1`` (two-sided)."""
    n = len(p_short)
    return np.ones(n), np.ones(n)


def weights_att(p_short: np.ndarray, p1: float) -> tuple[np.ndarray, np.ndarray]:
    """ATT weights: ``ell(1, X) = 1 / p1``, ``ell(0, X) = 0`` (one-sided).

    ``p1`` is the marginal treated share, passed explicitly as its sample analog
    ``mean(D)`` (Table ``tab:no_scores_ATE_ATT_ATU`` note) -- the same convention
    as the oracle's ATT representer.
    """
    n = len(p_short)
    return np.full(n, 1.0 / p1), np.zeros(n)


def weights_atu(p_short: np.ndarray, p1: float) -> tuple[np.ndarray, np.ndarray]:
    """ATU weights: ``ell(1, X) = 0``, ``ell(0, X) = 1 / p0`` (one-sided).

    ``p0 = 1 - p1`` is the marginal untreated share; ``p1`` is passed explicitly
    as its sample analog ``mean(D)`` (see :func:`weights_att`).
    """
    n = len(p_short)
    return np.zeros(n), np.full(n, 1.0 / (1.0 - p1))


def weights_gate(
    p_short: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Group ATE weights for a covariate group: ``ell = 1{mask} / mean(mask)``.

    The group is defined on ``X`` only and the same weight applies to both
    treatment arms, giving the ATE restricted to the subgroup (two-sided).
    """
    mask = np.asarray(mask, dtype=float)
    p_g = float(np.mean(mask))
    if p_g == 0.0:
        raise ValueError("Subgroup mask selects no observations.")
    w = mask / p_g
    return w, w
