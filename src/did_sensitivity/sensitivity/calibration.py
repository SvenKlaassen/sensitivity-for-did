"""Quasi-Gaussian calibration of the treatment-side sensitivity input.

Maps a confounding-strength scalar ``mu2`` to the ratio
``R2_alpha(mu2) = E[alpha_s^2] / E[alpha(mu)^2]`` for a binary-treatment Riesz
representer.

The confounder ``A`` enters only through the long propensity
``p(X, A; mu) = Phi( (Phi^{-1}(p(X)) - mu A) / sqrt(1 - mu^2) )`` with
``mu = sqrt(mu2)``, which averages back to ``p(X)`` over ``A ~ N(0, 1)``. A
representer is therefore the pair of values ``alpha(1, .)``, ``alpha(0, .)`` as a
function of the propensity, and with ``D | X, A ~ Bernoulli(p(X, A; mu))`` the
second moment is the closed-form Bernoulli mixture integrated over ``A``::

    E[alpha^2 | X] = E_{A~N(0,1)}[ p_long alpha(1)^2 + (1 - p_long) alpha(0)^2 ]
    E[alpha^2]     = E_X[ E[alpha^2 | X] ].

No Monte Carlo over ``D`` or ``A`` is needed: the mixture over ``D`` is closed form
and the 1-D Gaussian integral over ``A`` is evaluated by Gauss-Hermite quadrature,
so the computation is deterministic.

A representer is passed as a callable ``alpha(d, p)`` returning the value at
treatment ``d in {0, 1}`` for a propensity array ``p``. For the inverse-propensity
weights of the weighted average treatment effects the population second moment
``E[alpha(mu)^2]`` is finite only on the weak-overlap domain ``mu2 in [0, 1/2)``;
at ``mu2 = 1/2`` it diverges and the ratio ``R2_alpha`` drops to 0.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.stats import norm

from .weights import weights_ate, weights_att, weights_atu, weights_gate

# A representer is a callable ``alpha(d, p)`` returning the representer value for
# treatment value ``d in {0, 1}`` given a propensity array ``p`` (short or long).
Representer = Callable[[int, np.ndarray], np.ndarray]

__all__ = [
    "Representer",
    "WEAK_OVERLAP_THRESHOLD",
    "long_propensity",
    "conditional_second_moment",
    "representer_second_moment",
    "r2_alpha",
    "long_representer_signal",
    "short_representer_signal",
    "ipw_representer",
    "estimand_representer",
]

# Clip bound for the probit inverse so Phi^{-1}(0/1) stays finite.
_P_CLIP = 1e-2

# Default limits of the long propensity in :func:`long_representer_signal`.
_LONG_CLIP = (_P_CLIP, 1 - _P_CLIP)

# Supported target estimands: the rows of appendix Table ``tab:no_scores_ATE_ATT_ATU``.
# GATE/GATX has no per-estimand score row in the paper and is not supported by the
# estimand-keyed helpers.
_ESTIMANDS = ("ATE", "ATT", "ATU")


def _validate_estimand(estimand: str) -> str:
    key = str(estimand).upper()
    if key not in _ESTIMANDS:
        raise ValueError(f"estimand must be one of {_ESTIMANDS}, got {estimand!r}.")
    return key


def _normalize_estimands(estimand) -> list[str]:
    """Validated estimand list from a name or sequence of names."""
    if isinstance(estimand, str):
        return [_validate_estimand(estimand)]
    keys = [_validate_estimand(e) for e in estimand]
    if not keys:
        raise ValueError("estimand sequence must be non-empty.")
    if len(set(keys)) != len(keys):
        raise ValueError(f"estimand sequence has duplicates: {keys}.")
    return keys


# Weak-overlap threshold: for inverse-propensity representers the population
# second moment E[alpha(mu)^2] diverges once mu2 reaches this value.
WEAK_OVERLAP_THRESHOLD = 0.5


def long_propensity(
    p_short: np.ndarray, a: np.ndarray, mu2: float, p_clip: float = _P_CLIP
) -> np.ndarray:
    r"""Long propensity ``p(X, A; mu) = Phi((Phi^{-1}(p) - mu a) / sqrt(1 - mu^2))``.

    ``mu = sqrt(mu2)``. Averaging over ``A ~ N(0, 1)`` returns ``p_short``.

    Parameters
    ----------
    p_short : np.ndarray
        Short propensity ``p(X)`` values.
    a : np.ndarray
        Confounder draws / quadrature nodes, broadcastable against ``p_short``.
    mu2 : float
        Confounding-strength share in ``[0, 1)``.
    p_clip : float, default ``_P_CLIP``
        Propensity clip bound. Pass a smaller value (e.g. ``1e-10``) to let
        propensities approach 0/1 near ``mu2 -> 1/2``.
    """
    if not 0.0 <= mu2 < 1.0:
        raise ValueError(f"mu2 must lie in [0, 1); got {mu2}.")
    if mu2 == 0.0:
        shape = np.broadcast_shapes(np.shape(p_short), np.shape(a))
        return np.broadcast_to(p_short, shape).copy()
    p_clipped = np.clip(p_short, p_clip, 1 - p_clip)
    return norm.cdf(_long_probit(norm.ppf(p_clipped), a, mu2))


def _long_probit(probit_short: np.ndarray, a: np.ndarray, mu2: float) -> np.ndarray:
    """Probit of the long propensity, ``(Phi^{-1}(p) - mu a) / sqrt(1 - mu2)``."""
    return (probit_short - np.sqrt(mu2) * a) / np.sqrt(1 - mu2)


def _gauss_hermite_nodes(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights for ``E_{A~N(0,1)}[g(A)] ~ sum w_i g(x_i)``.

    Probabilists' Hermite quadrature (weight ``exp(-x^2 / 2)``); weights rescaled
    by ``1 / sqrt(2 pi)`` to integrate against the standard normal density.
    """
    nodes, weights = hermegauss(n_nodes)
    return nodes, weights / np.sqrt(2.0 * np.pi)


def _mixture_second_moment(
    alpha: Representer, p: np.ndarray, p_clip: float = _P_CLIP
) -> np.ndarray:
    """Bernoulli mixture ``p alpha(1)^2 + (1 - p) alpha(0)^2`` at propensity ``p``.

    The propensity is clipped to ``[p_clip, 1 - p_clip]`` so the long propensity
    saturating to exactly 0/1 at extreme quadrature nodes does not produce
    ``0 * inf``.
    """
    q = np.clip(p, p_clip, 1 - p_clip)
    return q * alpha(1, q) ** 2 + (1 - q) * alpha(0, q) ** 2


def conditional_second_moment(
    p_short: np.ndarray,
    alpha: Representer,
    mu2: float,
    n_nodes: int = 64,
    p_clip: float = _P_CLIP,
) -> np.ndarray:
    r"""Per-observation conditional second moment ``E[alpha(mu)^2 | X]``.

    Integrates the Bernoulli mixture over ``A ~ N(0, 1)`` by Gauss-Hermite
    quadrature, evaluating the representer at the long propensity ``p(X, A; mu)``.
    Returns one value per ``p_short`` entry. At ``mu2 == 0`` the long propensity
    equals ``p_short`` and this returns ``E[alpha_s^2 | X]``. Valid for
    ``mu2 in [0, 1)``.

    Parameters
    ----------
    p_short : np.ndarray
        Sample of short propensities ``p(X)``, shape ``(n,)``.
    alpha : Representer
        Callable ``alpha(d, p)`` giving the representer value at treatment ``d``
        for a propensity array ``p``; must broadcast over the trailing
        (quadrature) axis when ``p`` is 2-D.
    mu2 : float
        Confounding-strength share in ``[0, 1)``.
    n_nodes : int
        Number of Gauss-Hermite nodes for the ``A`` integral.
    p_clip : float, default ``_P_CLIP``
        Propensity clip bound, passed to :func:`long_propensity` and the
        internal Bernoulli mixture.
    """
    p_short = np.asarray(p_short, dtype=float)
    if mu2 == 0.0:
        return _mixture_second_moment(alpha, p_short, p_clip=p_clip)

    nodes, weights = _gauss_hermite_nodes(n_nodes)
    p_long = long_propensity(
        p_short[:, None], nodes[None, :], mu2, p_clip=p_clip
    )  # (n, n_nodes)
    m = _mixture_second_moment(alpha, p_long, p_clip=p_clip)  # (n, n_nodes)
    return m @ weights  # E_A[... | X], shape (n,)


def representer_second_moment(
    p_short: np.ndarray,
    alpha: Representer,
    mu2: float,
    n_nodes: int = 64,
    p_clip: float = _P_CLIP,
) -> float:
    r"""Population second moment ``E[alpha(mu)^2] = E_X[ E[alpha(mu)^2 | X] ]``.

    Sample mean of :func:`conditional_second_moment`. Restricted to the
    weak-overlap domain ``mu2 in [0, 1/2)``: for inverse-propensity representers
    the moment diverges at ``mu2 = 1/2`` (see :data:`WEAK_OVERLAP_THRESHOLD`), so
    values at or beyond it are not computed. ``p_clip`` is the propensity clip
    bound passed to :func:`conditional_second_moment`.
    """
    if not 0.0 <= mu2 < WEAK_OVERLAP_THRESHOLD:
        raise ValueError(
            f"mu2 must lie in [0, {WEAK_OVERLAP_THRESHOLD}) (weak-overlap "
            f"threshold); got {mu2}."
        )
    return float(
        np.mean(conditional_second_moment(p_short, alpha, mu2, n_nodes, p_clip=p_clip))
    )


def r2_alpha(
    p_short: np.ndarray,
    alpha: Representer,
    mu2: float,
    n_nodes: int = 64,
    p_clip: float = _P_CLIP,
) -> float:
    r"""Ratio ``R2_alpha(mu2) = E[alpha_s^2] / E[alpha(mu)^2]`` in ``(0, 1]``.

    Equals 1 at ``mu2 == 0`` and is nonincreasing in ``mu2`` over the weak-overlap
    domain ``[0, 1/2)``. ``alpha_s`` is the same callable evaluated at the short
    propensity. ``p_clip`` is the propensity clip bound passed to
    :func:`representer_second_moment`.
    """
    num = representer_second_moment(p_short, alpha, 0.0, n_nodes, p_clip=p_clip)
    den = representer_second_moment(p_short, alpha, mu2, n_nodes, p_clip=p_clip)
    return num / den


def _estimand_blocks(estimand: str, p1: float):
    r"""Per-estimand integrand pair ``(g, gdot)`` with the scale folded in.

    Building blocks of appendix Table ``tab:no_scores_ATE_ATT_ATU``: ``g(q)`` is the
    integrand of the conditional representer second moment (``f_X`` at ``q = p``,
    ``m_mu``'s ``A``-integrand at ``q = q_mu``) and ``gdot(q)`` its ``q``-derivative
    (``dot f_X`` / the ``kappa_mu``-free factor of ``dot m_mu``). ``p1 = E[D]`` and
    ``p0 = 1 - p1`` are the marginal shares (sample analogs ``mean(D)`` /
    ``1 - mean(D)``, treated as fixed).
    """
    key = estimand.upper()
    if key == "ATT":
        c = 1.0 / p1**2
        return (lambda q: c * q / (1 - q), lambda q: c / (1 - q) ** 2)
    if key == "ATE":
        return (
            lambda q: 1.0 / (q * (1 - q)),
            lambda q: -1.0 / q**2 + 1.0 / (1 - q) ** 2,
        )
    if key == "ATU":
        c = 1.0 / (1.0 - p1) ** 2
        return (lambda q: c * (1 - q) / q, lambda q: -c / q**2)
    raise ValueError(
        f"estimand must be 'ATE', 'ATT' or 'ATU', got {estimand!r} "
        "(GATE has no per-estimand score row in the paper and is not supported)."
    )


def short_representer_signal(
    d: np.ndarray,
    p_short: np.ndarray,
    p1: float,
    estimand: str = "ATT",
) -> np.ndarray:
    r"""Per-observation Neyman-orthogonal signal for the short representer moment.

    The uncentered signal ``Gamma_{nu_s^2} = f_X(p) + dot f_X(p) (D - p)`` whose
    cell mean estimates ``nu_s^2 = E[alpha_s^2]`` (part1 Table
    ``tab:orth_scores_bounds_intro`` row ``nu_s^2``; per-estimand ``f_X`` /
    ``dot f_X`` from appendix Table
    ``tab:no_scores_ATE_ATT_ATU``). Coincides exactly with
    :func:`long_representer_signal` at ``mu2 = 0``.

    Parameters
    ----------
    d : np.ndarray
        Treatment indicator in the cell, shape ``(n,)``.
    p_short : np.ndarray
        Short propensity ``p(X)`` in the cell, shape ``(n,)``.
    p1 : float
        Treated share ``E[D]`` in the cell (``p0 = 1 - p1`` for the ATU).
    estimand : {"ATE", "ATT", "ATU"}, default "ATT"
        Target estimand selecting the ``f_X`` row.
    """
    d = np.asarray(d, dtype=float)
    q = np.clip(np.asarray(p_short, dtype=float), _P_CLIP, 1 - _P_CLIP)
    g, gdot = _estimand_blocks(estimand, p1)
    return g(q) + gdot(q) * (d - q)


def _validate_long_clip(long_clip: tuple[float, float], estimand: str) -> None:
    """Limits must be ordered in ``[0, 1]`` and exclude the estimand's poles."""
    lo, hi = long_clip
    if not 0.0 <= lo < hi <= 1.0:
        raise ValueError(f"long_clip must satisfy 0 <= lo < hi <= 1, got {long_clip}.")
    key = estimand.upper()
    if (lo == 0.0 and key != "ATT") or (hi == 1.0 and key != "ATU"):
        raise ValueError(
            f"long_clip={long_clip} includes a pole of the {key} representer: only "
            "the ATT allows a lower limit of 0 and only the ATU an upper limit of 1."
        )


def long_representer_signal(
    d: np.ndarray,
    p_short: np.ndarray,
    p1: float,
    mu2: float,
    estimand: str = "ATT",
    n_nodes: int = 64,
    long_clip: tuple[float, float] = _LONG_CLIP,
) -> np.ndarray:
    r"""Per-observation Neyman-orthogonal signal for the long representer moment.

    The uncentered signal ``Gamma_nu = m_mu(X, p) + dot m_mu(X, p) (D - p)`` of
    Proposition ``prop:no_score_R2mu``, with the per-estimand ``m_mu`` /
    ``dot m_mu`` rows of appendix Table ``tab:no_scores_ATE_ATT_ATU`` (``q_mu`` /
    ``kappa_mu`` per eq. ``qmu_kappa_def``). Its mean over the cell estimates
    ``nu^2(mu)``. The ``A``-integrals are Gauss-Hermite quadratures, so the result
    is deterministic.

    Parameters
    ----------
    d : np.ndarray
        Treatment indicator in the cell, shape ``(n,)``.
    p_short : np.ndarray
        Short propensity ``p(X)`` in the cell, shape ``(n,)``.
    p1 : float
        Treated share ``E[D]`` in the cell (``p0 = 1 - p1`` for the ATU).
    mu2 : float
        Confounding-strength share in ``[0, 1/2)``.
    estimand : {"ATE", "ATT", "ATU"}, default "ATT"
        Target estimand selecting the ``m_mu`` row.
    n_nodes : int
        Number of Gauss-Hermite nodes for the ``A`` integral.
    long_clip : tuple of float, default ``(0.01, 0.99)``
        Lower and upper limit of the long propensity. The short propensity keeps
        its own clip. A lower limit of 0 is allowed for the ATT, whose representer
        has a pole only at one, and an upper limit of 1 for the ATU.
    """
    _validate_long_clip(long_clip, estimand)
    lo, hi = long_clip
    d = np.asarray(d, dtype=float)
    q = np.clip(np.asarray(p_short, dtype=float), _P_CLIP, 1 - _P_CLIP)
    g, gdot = _estimand_blocks(estimand, p1)

    if mu2 == 0.0:
        # Clipped residual (d - q): identical to short_representer_signal.
        return g(q) + gdot(q) * (d - q)

    nodes, weights = _gauss_hermite_nodes(n_nodes)
    probit_short = norm.ppf(q)
    probit_long = _long_probit(probit_short[:, None], nodes[None, :], mu2)
    p_long = norm.cdf(probit_long)  # (n, n_nodes)
    q_long = np.clip(p_long, lo, hi)

    m_mu = g(q_long) @ weights  # (n,)

    # kappa = d p_long / d p at fixed A (chain rule through the long probit).
    # Where a limit binds, the clipped value does not move with p, so the
    # derivative of the clipped m_mu has kappa = 0 there. mdot_mu is the exact
    # p-derivative of the quadrature sum m_mu (the same rule r2_alpha uses), not
    # of the exact integral; the two differ near the clip but the score is
    # orthogonal only for the m_mu it is paired with.
    kappa = norm.pdf(probit_long) / (np.sqrt(1 - mu2) * norm.pdf(probit_short)[:, None])
    kappa = kappa * ((p_long > lo) & (p_long < hi))
    mdot_mu = (gdot(q_long) * kappa) @ weights  # (n,)

    return m_mu + mdot_mu * (d - q)


def ipw_representer(ell1: np.ndarray, ell0: np.ndarray) -> Representer:
    r"""IPW representer ``alpha(d, p)`` for weights ``ell1 = ell(1, X)``, ``ell0``.

    ``alpha(1, p) = lbar / p``, ``alpha(0, p) = -lbar / (1 - p)`` with
    ``lbar = ell1 p + ell0 (1 - p)``. The weights are functions of ``X`` only and
    broadcast over the trailing quadrature axis.
    """
    ell1 = np.asarray(ell1, dtype=float)
    ell0 = np.asarray(ell0, dtype=float)

    def alpha(d: int, p: np.ndarray) -> np.ndarray:
        # Align weights (shape (n,)) with p (shape (n,) or (n, n_nodes)).
        extra = (1,) * (np.ndim(p) - 1)
        e1 = ell1.reshape(ell1.shape + extra)
        e0 = ell0.reshape(ell0.shape + extra)
        lbar = e1 * p + e0 * (1 - p)
        if d == 1:
            return lbar / p
        return -lbar / (1 - p)

    return alpha


def estimand_representer(
    name: str,
    p_short: np.ndarray,
    p1: float | None = None,
    mask: np.ndarray | None = None,
) -> Representer:
    """Build the IPW ``alpha(d, p)`` for a named estimand (ATE/ATT/ATU/GATE).

    ATT/ATU require the marginal treated share ``p1``, passed explicitly as its
    sample analog ``mean(D)`` (no fitted-propensity fallback). ``p1`` enters only
    as the constant scale ``1/p1`` (``1/p0``), which cancels in the
    :func:`r2_alpha` ratio -- so for R2 curves any positive value gives the same
    curve, but the representer values themselves depend on it.
    """
    key = name.upper()
    if key in ("ATT", "ATU") and p1 is None:
        raise ValueError(f"Estimand {key!r} requires the treated share `p1`.")
    if key == "ATE":
        return ipw_representer(*weights_ate(p_short))
    if key == "ATT":
        return ipw_representer(*weights_att(p_short, p1))
    if key == "ATU":
        return ipw_representer(*weights_atu(p_short, p1))
    if key == "GATE":
        if mask is None:
            raise ValueError("Estimand 'GATE' requires a subgroup `mask`.")
        return ipw_representer(*weights_gate(p_short, mask))
    raise ValueError(f"Unknown estimand {name!r}.")
