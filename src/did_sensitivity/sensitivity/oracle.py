"""Oracle sensitivity parameters per DiD cell.

Cellwise values of the sensitivity parameters, evaluated in **closed form** on a
large simulated draw with the otherwise-unobserved confounder ``A`` revealed.
Nothing is fitted: every nuisance this DGP needs is available analytically for
each ``dgp_type``, ``assignment_method`` and ``control_group``.

The two outcome-side nuisances follow from the DGP's factor structure. With the
loading ``L = gamma * amp(X, nu) @ b(u).T`` and the basis gap
``db = b(u_eval) - b(u_pre)``, the amplitude noise ``nu`` is independent of ``A``
and of assignment given ``X``, so the conditional-mean loading gap is
``dLbar(X) = gamma * (E[amp | X] @ db)`` and

    g - g_s = dLbar(X) * (A - E[A | X, D])
    dY - g_s = (g - g_s) + A * (dL - dLbar) + d_epsilon

with the unit-level terms ``f_reg``, ``delta_t``, ``eta_i`` and ``delta_e`` all
cancelling. The treatment side uses the long group probabilities ``P(G | X, A)``
and their ``A``-marginal -- which is *not* the DGP's exported ``p_group_short``,
that being the input to the long map rather than its marginal.

Output schema: estimand-independent columns once, representer-dependent columns
prefixed per estimand.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.metrics import d2_log_loss_score, r2_score

from ..dgps import (
    DEFAULT_X_COLS,
    expected_loading_amplitude,
    loading_basis,
    long_group_probabilities,
)
from .calibration import (
    _P_CLIP,
    Representer,
    _gauss_hermite_nodes,
    _normalize_estimands,
    estimand_representer,
    r2_alpha,
)
from .utils import cell_membership, mckelvey_zavoina_r2

__all__ = ["cs_cell_grid", "oracle_sensitivity_parameters"]

# Upper end of the mu^2 search interval, kept below the weak-overlap threshold
# mu^2 = 1/2 where the ATT odds moment diverges (calibration.WEAK_OVERLAP_THRESHOLD).
_MU2_MAX = 0.476

# Raw latent features. The loading reads these for *every* dgp_type
# (`_compute_latent_loadings` is called on `x`, never on `z`), so unlike the
# estimator's feature set they are not dgp_type-dependent. The treatment side
# needs no feature columns at all: the exported `p_group_short_*` already encode
# whichever features the DGP's propensity used.

# Tolerance of the loading round-trip check in `_panel_arrays`: the
# reconstruction gamma * amp @ b(u).T must reproduce the exported realized
# loading. Guards against a mismatched gamma, a trimmed period grid
# (anticipation) or an out-of-family change to `loading_amplitudes` /
# `loading_basis`.
_LOADING_RTOL = 1e-8


def cs_cell_grid(df: pd.DataFrame) -> list[tuple[float, float, float]]:
    """Callaway--Sant'Anna cell grid ``(g, t_pre, t_eval)`` for a float panel.

    Universal baseline: per cohort ``g``, every period ``t_eval != g-1`` is
    paired with the fixed pre-treatment baseline ``t_pre = g-1`` (the last
    period before treatment), matching doubleml's ``gt_combinations="universal"``
    (:func:`did_sensitivity.sensitivity.cellwise._fit_did_multi`) -- the two
    grids must agree exactly, since :func:`~.cellwise._validate_sensitivity`
    raises on any mismatch.
    """
    periods = np.sort(df["t"].unique())
    cohorts = np.sort(df.loc[np.isfinite(df["d"]), "d"].unique())
    cells = []
    for g in cohorts:
        base = periods[periods < g][-1]
        for t_eval in periods[periods != base]:
            cells.append((float(g), float(base), float(t_eval)))
    return cells


def _group_columns(df: pd.DataFrame) -> list[str]:
    """The ``p_group_short_{j}`` columns in the DGP's export order.

    Ordered by adoption date with never-treated last, matching the column order
    of the cohort array ``sort(unique(d))`` (``inf`` sorts last).
    """
    cols = [c for c in df.columns if c.startswith("p_group_short_")]
    if not cols:
        raise KeyError(
            "panel is missing the `p_group_short_*` columns the oracle needs; "
            "it must come from `make_confounded_did_data`."
        )
    return sorted(cols, key=lambda c: int(c.rsplit("_", 1)[1]))


def _panel_arrays(
    df: pd.DataFrame, mu2: float, gamma: float, assignment_method: str
) -> dict:
    """Unit-level arrays for the whole panel, computed once.

    Everything here is cell-independent, so hoisting it out of the cell loop
    turns the two wide pivots and the group quadrature into one-off costs
    instead of per-cell ones. Expects a ``time_type="float"`` panel
    (never-treated coded ``inf``).

    The outcome ``y`` enters only the total variation behind the outcome R2. Every
    other outcome-side quantity is a closed form in the loading, the confounder
    and the noise. The realized loading is checked against its own
    reconstruction ``gamma * amp @ b(u).T``, which pins down ``gamma``, the
    period grid and the loading family in one go.
    """
    periods = np.sort(df["t"].unique())
    outcome = df.pivot(index="id", columns="t", values="y")[periods]
    loading = df.pivot(index="id", columns="t", values="latent_loading")[periods]
    eps = df.pivot(index="id", columns="t", values="epsilon")[periods]
    static = df.groupby("id").first()

    amp_cols = sorted(c for c in static.columns if c.startswith("loading_amp_"))
    amplitude = static[amp_cols].to_numpy()
    basis = loading_basis(np.linspace(0.0, 1.0, len(periods)))
    if not np.allclose(
        gamma * (amplitude @ basis.T),
        loading.to_numpy(),
        rtol=_LOADING_RTOL,
        atol=_LOADING_RTOL,
    ):
        raise ValueError(
            "the loading reconstruction gamma * amp @ b(u).T does not reproduce "
            "the panel's realized loading -- check `gamma`, the period grid "
            "(anticipation trimming) and the `loading_amplitudes` contract."
        )

    p_group_short = static[_group_columns(df)].to_numpy()
    mean_a, p_short = _expected_confounder_given_group(
        p_group_short, mu2, assignment_method
    )
    return {
        "periods": periods,
        "basis": basis,
        "position": {float(t): i for i, t in enumerate(periods)},
        "outcome": outcome.to_numpy(),
        "loading": loading.to_numpy(),
        "epsilon": eps.to_numpy(),
        "expected_amplitude": expected_loading_amplitude(
            static[list(DEFAULT_X_COLS)].to_numpy()
        ),
        "a": static["A"].to_numpy(),
        "cohort": static["d"].to_numpy(),
        "p_group_short": p_group_short,
        "mean_a": mean_a,
        "p_short": p_short,
    }


def _cell_frame(
    panel: dict,
    g: float,
    t_eval: float,
    control_group: str,
    db: np.ndarray,
    gamma: float,
) -> dict[str, np.ndarray]:
    """Slice :func:`_panel_arrays` down to one cell's units.

    The cell is cohort ``g`` plus its eligible controls under
    :func:`~did_sensitivity.sensitivity.utils.cell_membership` -- the same rule
    the estimator's ``DoubleMLDIDMulti`` fit applies.
    """
    treated, control = cell_membership(panel["cohort"], g, t_eval, control_group)
    keep = treated | control
    return {
        "d_loading_bar": gamma * (panel["expected_amplitude"][keep] @ db),
        "a": panel["a"][keep],
        "cohort": panel["cohort"][keep],
        "p_group_short": panel["p_group_short"][keep],
        "mean_a": panel["mean_a"][keep],
        "p_short": panel["p_short"][keep],
        "keep": keep,
    }


def _expected_confounder_given_group(
    p_group_short: np.ndarray,
    mu2: float,
    assignment_method: str,
    n_nodes: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """``E[A | G = g, X]`` for each group and ``P(G = g | X)`` integrated over A.

    Gauss-Hermite quadrature of the known long multinomial:
    ``E[A | G = g, X] = E_a[a P(G=g | X, a)] / E_a[P(G=g | X, a)]``.
    Returns two ``(n, G)`` arrays (conditional means, group probabilities).

    The returned ``prob`` is the *true* short multinomial. It is not the
    ``p_group_short`` argument: the DGP draws ``G | X, A`` from
    ``long_group_probabilities(p_group_short, A, ...)``, and that map does not
    preserve its input as the ``A``-marginal (they differ by up to ~3 points
    here). ``prob`` is what the realized cohort shares follow, so it is what the
    oracle's short propensity must be built from.

    Supplies the oracle's short propensity and short outcome model, and is also
    read directly by the parallel-trends diagnostic in
    ``notebooks/example_bounds.ipynb``.
    """
    nodes, weights = _gauss_hermite_nodes(n_nodes)
    a_nodes = np.broadcast_to(nodes, (p_group_short.shape[0], n_nodes))
    p_long = long_group_probabilities(
        p_group_short, a_nodes, mu2, assignment_method
    )  # (n, n_nodes, G)
    prob = np.einsum("nmg,m->ng", p_long, weights)
    mean_a = np.einsum("nmg,m->ng", p_long, weights * nodes) / np.maximum(prob, _P_CLIP)
    return mean_a, prob


def _analytic_cell_terms(
    cell: dict[str, np.ndarray],
    panel: dict,
    g: float,
    t_pre: float,
    t_eval: float,
    cohorts: np.ndarray,
    mu2: float,
    assignment_method: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form ``(delta_g, residual, p_s, p_long, D)`` on the cell population.

    ``delta_g = g - g_s`` is the long-minus-short outcome gap and ``residual =
    dY - g_s`` the short residual, both from the factor identities in the module
    docstring. The cell propensities condition on cell membership: the ratio of
    ``P(G = g | .)`` to the total probability of the cell's cohorts, at the true
    short ``P(G | X)`` and the long ``P(G | X, A)``.
    """
    a = cell["a"]
    d_loading_bar = cell["d_loading_bar"]
    p_group_short = cell["p_group_short"]

    col_of = {c: j for j, c in enumerate(cohorts)}
    treated_col = col_of[g]
    control_cols = [col_of[c] for c in np.unique(cell["cohort"]) if c != g]
    d = (cell["cohort"] == g).astype(float)

    # `p_short` is the quadrature A-marginal of the long multinomial, NOT the
    # exported `p_group_short` -- see `_expected_confounder_given_group`. Using
    # the exported array here leaves E[alpha - alpha_s] != 0, which breaks the
    # projection condition the bias identity rests on.
    mean_a, p_short = cell["mean_a"], cell["p_short"]

    # E[A | X, D]. Under not-yet-treated controls D = 0 pools several cohorts, so
    # the control value is the short-probability-weighted mix of their group
    # means -- not the unit's own cohort mean.
    control_p = p_short[:, control_cols]
    weights = control_p / np.maximum(control_p.sum(axis=1, keepdims=True), _P_CLIP)
    mean_a_control = (weights * mean_a[:, control_cols]).sum(axis=1)
    mean_a_given_d = np.where(d == 1.0, mean_a[:, treated_col], mean_a_control)

    keep = cell["keep"]
    i_pre, i_eval = panel["position"][t_pre], panel["position"][t_eval]
    d_loading = panel["loading"][keep, i_eval] - panel["loading"][keep, i_pre]
    d_epsilon = panel["epsilon"][keep, i_eval] - panel["epsilon"][keep, i_pre]

    delta_g = d_loading_bar * (a - mean_a_given_d)
    residual = delta_g + a * (d_loading - d_loading_bar) + d_epsilon

    def cell_propensity(p_group: np.ndarray) -> np.ndarray:
        num = p_group[:, treated_col]
        den = num + p_group[:, control_cols].sum(axis=1)
        return np.clip(num / np.maximum(den, _P_CLIP), _P_CLIP, 1 - _P_CLIP)

    p_s = cell_propensity(p_short)
    p_long = cell_propensity(
        long_group_probabilities(p_group_short, a, mu2, assignment_method)
    )
    return delta_g, residual, p_s, p_long, d


def _invert_mu2(
    p_short: np.ndarray,
    cf_d: float,
    alpha: Representer,
    n_nodes: int = 64,
) -> float:
    """Report the ``mu2`` that the quasi-Gaussian scale assigns to ``cf_d``.

    Inverts the quasi-Gaussian treatment-side map ``R2_alpha(mu2)`` for the
    ``mu2`` that reproduces the supplied ``cf_d``, so ``mu2`` is the
    interpretable confounding-strength scalar the quasi-Gaussian scale attaches
    to the true confounding -- a reporting device only, not an input to the
    bound. The expectation over the confounder uses Gauss-Hermite quadrature for
    ``A ~ N(0, 1)``.
    """
    if cf_d >= 0.99:
        return 0.0
    if cf_d <= 0.01:
        return _MU2_MAX

    def objective(mu2: float) -> float:
        return r2_alpha(p_short, alpha, mu2, n_nodes) - cf_d

    if objective(1e-8) <= 0.0:
        return 0.0
    if objective(_MU2_MAX) >= 0.0:
        return _MU2_MAX
    return float(brentq(objective, 1e-8, _MU2_MAX, xtol=1e-6))


def _estimand_cell_params(
    d: np.ndarray,
    p_s: np.ndarray,
    p_long: np.ndarray,
    delta_g: np.ndarray,
    p1: float,
    estimand: str,
) -> dict:
    """Representer-dependent cell parameters for one estimand.

    ``cf_d`` (the ratio ``R2_alpha``), ``rho``, the reported ``mu2`` and the
    representer scales ``nu2_s`` / ``nu2``, at the true short and long
    propensities. ``delta_g`` is the outcome-side gap ``g - g_s`` entering
    ``rho``; ``mu2`` is the quasi-Gaussian inversion of ``cf_d``
    (:func:`_invert_mu2`), a reported interpretability scale rather than a bound
    input.

    ``cf_d`` is formed in the residual parameterization
    ``nu2_s / (nu2_s + E[(alpha - alpha_s)^2])``. This equals the moment ratio
    ``E[alpha_s^2] / E[alpha^2]`` whenever the short representer is the
    L2-projection of the long one, which is exactly the condition under which the
    bias identity holds; taking the residual form makes the tabulated parameters
    reproduce ``|E[(g - g_s)(alpha - alpha_s)]|`` on the finite draw rather than
    up to that projection residual.
    """
    alpha_fn = estimand_representer(estimand, p_s, p1=p1)
    alpha_s = np.where(d == 1.0, alpha_fn(1, p_s), alpha_fn(0, p_s))
    alpha_long = np.where(d == 1.0, alpha_fn(1, p_long), alpha_fn(0, p_long))
    delta_alpha = alpha_long - alpha_s

    nu2_s = float(np.mean(alpha_s**2))
    nu2 = nu2_s + float(np.mean(delta_alpha**2))
    cf_d = float(np.clip(nu2_s / nu2, 0.01, 1.0))

    return {
        "cf_d": cf_d,
        "rho": float(np.corrcoef(delta_g, delta_alpha)[0, 1]),
        "mu2": _invert_mu2(p_s, cf_d, alpha=alpha_fn),
        "nu2_s": nu2_s,
        "nu2": nu2,
    }


def oracle_sensitivity_parameters(
    df: pd.DataFrame,
    estimand: str | tuple[str, ...] | list[str] = "ATT",
    cells: list[tuple[float, float, float]] | None = None,
    *,
    mu2: float,
    gamma: float,
    assignment_method: str = "simultaneous",
    control_group: str = "never_treated",
) -> pd.DataFrame:
    """Oracle sensitivity parameters for every DiD cell.

    Every nuisance is evaluated at its true DGP value, so the returned
    parameters are the population quantities up to the Monte Carlo error of the
    supplied draw. No model is fitted and no RNG is consumed.

    The estimand-independent parameters appear once per cell:

    - ``cf_y``  = ``E[(g - g_s)^2] / E[(dY - g_s)^2]`` (``R2_{Y,k}``),
    - the short outcome residual variance ``sigma2_s`` and cell size ``n_obs``,
    - ``r2_y_dx`` = ``1 - sigma2_s / Var(dY)``, the share of the outcome variance
      explained by ``D`` and ``X``,
    - ``r2_d_x`` = McKelvey--Zavoina R2 of the short cell propensity, the share
      of the variance of the latent treatment index explained by ``X``,
    - ``r2_y_dxa``, ``r2_d_xa`` = the same two R2 of the long regression and the
      long cell propensity, which add ``A``,
    - ``mcfadden`` = McFadden pseudo-R2 of the short cell propensity.

    The strength of ``A`` is ``(long - short) / (1 - short)``. For the outcome this
    is ``cf_y`` up to Monte Carlo error. For the treatment it is close to
    ``{e}_mu2``, which is read off the quasi-Gaussian scale and is noisier.

    The representer-dependent parameters carry an ``att_``/``ate_``/``atu_``
    prefix per requested estimand:

    - ``{e}_cf_d``  = ``E[alpha_s^2] / E[alpha^2]`` (``R2_{alpha~alpha_s,k}``),
    - ``{e}_rho``   = ``Cor(g - g_s, alpha - alpha_s)``,
    - ``{e}_mu2`` = quasi-Gaussian inversion of ``{e}_cf_d`` (interpretable
      confounding strength; reporting only, not a bound input),
    - identified scales ``{e}_nu2_s``, ``{e}_nu2``.

    Parameters
    ----------
    df : pd.DataFrame
        Panel from ``make_confounded_did_data(..., time_type="float")``.
    estimand : str or sequence of str, default "ATT"
        Target estimand(s) in {"ATE", "ATT", "ATU"}; one prefixed column block
        per estimand (the output schema does not depend on how many are
        requested).
    cells : list of (g, t_pre, t_eval), optional
        DiD cells to evaluate; defaults to :func:`cs_cell_grid`.
    mu2 : float
        The DGP's treatment-selection strength, as passed to
        ``make_confounded_did_data``. Not recoverable from the panel -- it
        governs ``P(G | X, A)``, of which only the ``A``-marginal is exported.
    gamma : float
        The DGP's loading scale, as passed to ``make_confounded_did_data``.
        Checked against the panel's realized loading gap.
    assignment_method : {"simultaneous", "sequential"}, default "simultaneous"
        Mechanism the panel was drawn under; selects how
        ``long_group_probabilities`` reconstructs ``P(G | X, A)``.
    control_group : {"never_treated", "not_yet_treated"}, default "never_treated"
        Cell control set, via
        :func:`~did_sensitivity.sensitivity.utils.cell_membership` -- the same
        rule the estimator's fit applies, so the calibration inputs are computed
        on the population the bounds are formed on.

    Notes
    -----
    Under sequential assignment the g-vs-never-treated long propensity is a
    survival composition rather than the single-``mu`` quasi-Gaussian form, so the
    reported ``{e}_mu2`` is *cohort-varying*: it tracks the DGP ``mu^2`` for the
    last treated cohort (empty survivor product) and drifts up for earlier
    cohorts.

    Under ``"not_yet_treated"`` the control set is the units untreated at
    ``max(t_eval, g)``, so it shrinks as that period grows and the cell
    population is cell-specific rather than the one never-treated group. Cells
    whose comparison period is the last one have no later cohorts to add and are
    therefore identical to their never-treated counterparts.
    """
    if assignment_method not in ("simultaneous", "sequential"):
        raise ValueError(
            "assignment_method must be 'simultaneous' or 'sequential'; "
            f"got {assignment_method!r}."
        )
    estimands = _normalize_estimands(estimand)
    if cells is None:
        cells = cs_cell_grid(df)

    cohorts = np.sort(df["d"].unique())
    n_groups = len(_group_columns(df))
    if len(cohorts) != n_groups:
        raise ValueError(
            f"panel has {len(cohorts)} distinct cohorts but {n_groups} "
            "`p_group_short_*` columns; the group ordering cannot be aligned."
        )
    panel = _panel_arrays(df, mu2, gamma, assignment_method)
    basis, position = panel["basis"], panel["position"]

    rows = []
    for g, t_pre, t_eval in cells:
        i_pre, i_eval = position[t_pre], position[t_eval]
        db = basis[i_eval] - basis[i_pre]
        cell = _cell_frame(panel, g, t_eval, control_group, db, gamma)
        delta_g, residual, p_s, p_long, d = _analytic_cell_terms(
            cell, panel, g, t_pre, t_eval, cohorts, mu2, assignment_method
        )

        sigma2_s = float(np.mean(residual**2))
        outcome = panel["outcome"][cell["keep"]]
        dy = outcome[:, i_eval] - outcome[:, i_pre]
        row = {
            "g": g,
            "t_pre": t_pre,
            "t_eval": t_eval,
            "delta_t": t_eval - t_pre,
            "cf_y": float(np.clip(np.mean(delta_g**2) / sigma2_s, 0.0, 0.99)),
            "sigma2_s": sigma2_s,
            "n_obs": len(d),
            "r2_y_dx": r2_score(dy, dy - residual),
            "r2_y_dxa": r2_score(dy, dy - residual + delta_g),
            "r2_d_x": mckelvey_zavoina_r2(p_s),
            "r2_d_xa": mckelvey_zavoina_r2(p_long),
            "mcfadden": d2_log_loss_score(d, p_s),
        }
        p1 = float(d.mean())
        for e in estimands:
            prefix = e.lower() + "_"
            params = _estimand_cell_params(d, p_s, p_long, delta_g, p1, e)
            row.update({prefix + key: val for key, val in params.items()})
        rows.append(row)

    return pd.DataFrame(rows)
