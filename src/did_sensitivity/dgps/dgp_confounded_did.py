"""Bounded latent-factor DGP for staggered-adoption DID simulations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.polynomial.hermite_e import hermegauss
from scipy.linalg import toeplitz
from scipy.stats import norm

# Covariates the panel exports and every estimator conditions on. The DGP's true
# functions read the same columns, so both indices are linear in what is observed.
DEFAULT_X_COLS = ("X1", "X2", "X3", "X4")


def _generate_features(n_obs: int, c: float, dim_x: int = 4) -> np.ndarray:
    cov_mat = toeplitz([np.power(c, k) for k in range(dim_x)])
    return np.random.multivariate_normal(np.zeros(dim_x), cov_mat, size=n_obs)


def _f_reg_time(w: np.ndarray, n_time_periods: int) -> np.ndarray:
    coef_vec = np.array([27.4, 13.7, 13.7, 13.7])
    coef_matrix = np.array(
        [
            coef_vec * (i_time / n_time_periods)
            for i_time in range(1, n_time_periods + 1)
        ]
    ).T
    return 210 + w @ coef_matrix


def _quasi_gaussian_long_propensity_binary(
    p_short: np.ndarray, A: np.ndarray, mu: float
) -> np.ndarray:
    """
    Long propensity score under quasi-Gaussian calibration for binary treatment.

    p(X, A; mu) = Phi((Phi^{-1}(p(X)) - mu * A) / sqrt(1 - mu^2))

    Satisfies E[p(X, A; mu) | X] = p(X) when A ~ N(0, 1) independent of X.
    """
    if mu == 0:
        return p_short

    p_clipped = np.clip(p_short, 1e-6, 1 - 1e-6)
    probit_short = norm.ppf(p_clipped)
    probit_long = (probit_short - mu * A) / np.sqrt(1 - mu**2)
    return norm.cdf(probit_long)


def _f_ps_groups_heterogeneous(w: np.ndarray, xi: float, n_groups: int) -> np.ndarray:
    """
    Group-specific propensity logits with distinct linear shapes and mild decay.

    Builds a library of 2*dim_x archetypes from cyclic permutations of the base
    coefficient vector plus their sign-flips. Each treated group g is assigned
    archetype g % n_archetypes, scaled by a mild decay 0.5 + 0.5*(1 - g/n_non_nt)
    so the last treated group retains half the selection strength of the first.
    The never-treated group (last) keeps a zero logit (reference category).

    Returns shape (n_obs, n_groups).
    """
    dim_x = w.shape[1]
    base = np.array([-1.0, 0.5, -0.25, -0.2])

    rotations = [np.roll(base, j) for j in range(dim_x)]
    flipped = [np.roll(-base, j) for j in range(dim_x)]
    archetypes = np.array(rotations + flipped)

    n_non_nt = n_groups - 1
    n_archetypes = len(archetypes)
    coef_matrix = np.zeros((dim_x, n_groups))
    for g in range(n_non_nt):
        direction = archetypes[g % n_archetypes]
        magnitude = 0.5 + 0.5 * (1.0 - g / n_non_nt)
        coef_matrix[:, g] = direction * magnitude

    return xi * (w @ coef_matrix)


def _short_multinomial(features_ps: np.ndarray, xi: float, n_groups: int) -> np.ndarray:
    """Short group-membership probabilities ``P(G = g | X)``, shape ``(n, G)``.

    Clipped heterogeneous logits -> softmax -> componentwise clip to
    ``[0.05, 0.95]`` -> renormalize. Deterministic in X; the never-treated
    group is the last column. Identical input object for both assignment
    mechanisms.
    """
    logits = np.clip(
        _f_ps_groups_heterogeneous(features_ps, xi, n_groups=n_groups),
        a_min=-2.5,
        a_max=2.5,
    )
    unnormalized_p = np.exp(logits)
    p = unnormalized_p / unnormalized_p.sum(axis=1, keepdims=True)
    p = np.clip(p, 0.05, 0.95)
    return p / p.sum(axis=1, keepdims=True)


def long_group_probabilities(
    p_group_short: np.ndarray,
    a: np.ndarray,
    mu2: float,
    assignment_method: str = "simultaneous",
) -> np.ndarray:
    """Long group-membership probabilities ``P(G = g | X, A = a)``.

    Reconstructs, for any confounder value, the exact multinomial the DGP
    assigns from -- the long probabilities are *known* under every mechanism,
    even where they do not take a single-mu quasi-Gaussian form per cell:

    - ``"simultaneous"``: quasi-Gaussian inflation of the cellwise-vs-NT short
      propensities, odds reconstruction with never-treated as reference.
    - ``"sequential"``: per-round short propensities ``p_g / sum_{g' >= g} p_g'``
      (deterministic in X), quasi-Gaussian inflation, survival product
      ``P(G=g) = q_g * prod_{g' < g} (1 - q_g')``.

    Parameters
    ----------
    p_group_short : np.ndarray
        Short multinomial ``P(G = g | X)``, shape ``(n, G)``, NT last
        (the ``p_group_short_{j}`` columns exported by the DGP).
    a : np.ndarray
        Confounder values, shape ``(n,)`` (realized) or ``(n, m)``
        (quadrature nodes per observation).
    mu2 : float
        Treatment-selection strength ``mu^2 in [0, 1)``.
    assignment_method : {"simultaneous", "sequential"}

    Returns
    -------
    np.ndarray
        Probabilities with shape ``a.shape + (G,)``.
    """
    p = np.asarray(p_group_short, dtype=float)
    a = np.asarray(a, dtype=float)
    squeeze = a.ndim == 1
    a2 = a[:, np.newaxis] if squeeze else a
    n_groups = p.shape[1]
    mu = np.sqrt(mu2)
    target_shape = np.broadcast_shapes((p.shape[0], 1), a2.shape)

    def qg(p_short_col: np.ndarray) -> np.ndarray:
        p_long = _quasi_gaussian_long_propensity_binary(
            p_short_col[:, np.newaxis], a2, mu
        )
        return np.broadcast_to(p_long, target_shape)

    if assignment_method == "simultaneous":
        p_nt = p[:, -1]
        odds = [
            (lambda q: q / (1 - q))(qg(p[:, g] / (p[:, g] + p_nt)))
            for g in range(n_groups - 1)
        ]
        denom = 1 + sum(odds)
        groups = [o / denom for o in odds] + [1 / denom]
    elif assignment_method == "sequential":
        survive = np.ones(target_shape)
        groups = []
        for g in range(n_groups - 1):
            q = qg(p[:, g] / p[:, g:].sum(axis=1))
            groups.append(survive * q)
            survive = survive * (1 - q)
        groups.append(survive)
    else:
        raise ValueError(
            "assignment_method must be 'simultaneous' or 'sequential'. "
            f"Got {assignment_method!r}."
        )

    out = np.stack(groups, axis=-1)
    return out[:, 0, :] if squeeze else out


def _assign_treatment_simultaneous(
    features_ps: np.ndarray,
    xi: float,
    n_treatment_groups: int,
    A: np.ndarray,
    mu: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Simultaneous multinomial assignment using heterogeneous group-specific shapes.

    Returns the assigned group indices and the short multinomial
    ``P(G = g | X)`` (shape ``(n_obs, n_groups)``, NT last), exported by the
    DGP for oracle computations.
    """
    n_obs = features_ps.shape[0]
    p_multinomial_short = _short_multinomial(features_ps, xi, n_treatment_groups)
    p_multinomial_long = long_group_probabilities(
        p_multinomial_short, A, mu**2, assignment_method="simultaneous"
    )

    d_index = np.array(
        [
            np.random.choice(n_treatment_groups, p=p_multinomial_long[i])
            for i in range(n_obs)
        ]
    )
    return d_index, p_multinomial_short


def _assign_treatment_sequential(
    features_ps: np.ndarray,
    xi: float,
    n_treatment_groups: int,
    A: np.ndarray,
    mu: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sequential binary assignment using heterogeneous group-specific shapes.

    Returns the assigned group indices and the short multinomial
    ``P(G = g | X)`` (shape ``(n_obs, n_groups)``, NT last), exported by the
    DGP for oracle computations.
    """
    n_obs = features_ps.shape[0]
    p_multinomial_short = _short_multinomial(features_ps, xi, n_treatment_groups)

    d_index = np.full(n_obs, n_treatment_groups - 1, dtype=int)
    remaining = np.ones(n_obs, dtype=bool)

    for g in range(n_treatment_groups - 1):
        if not remaining.any():
            break

        p_remaining = p_multinomial_short[remaining, g:].sum(axis=1)
        p_cellwise_short = p_multinomial_short[remaining, g] / p_remaining

        p_cellwise_long = _quasi_gaussian_long_propensity_binary(
            p_cellwise_short, A[remaining], mu
        )

        assign_to_g = np.random.random(remaining.sum()) < p_cellwise_long

        remaining_indices = np.where(remaining)[0]
        d_index[remaining_indices[assign_to_g]] = g
        remaining[remaining_indices[assign_to_g]] = False

    return d_index, p_multinomial_short


# Common phase of the sinusoidal loading. pi/8 keeps the loading gap nonzero
# for every DiD cell on the default T=5 grid (a unit-uniform random phase
# would average the parallel-trends violation to zero: E[cos(. + phi)] = 0,
# leaving the short estimand unbiased and nothing for the bounds to detect).
LOADING_PHASE = np.pi / 8


def loading_basis(u: np.ndarray | float) -> np.ndarray:
    """Deterministic time factors ``b_k(u)`` of the latent-factor loading.

    Shape ``u.shape + (K,)`` with ``K = 2`` components: a sine and a cosine at
    the common phase ``LOADING_PHASE``, scaled by ``1/sqrt(2)`` so that
    ``|amp @ b(u)| <= 1`` whenever every ``|amp_k| <= 1`` (hence
    ``|L_{i,t}| <= gamma``). With unit-specific amplitudes ``(a, c)`` the pair
    is a unit-specific amplitude-and-phase sinusoid,
    ``a sin(theta) + c cos(theta) = r sin(theta + phi)``, ``phi = atan2(c, a)``.

    Single source of truth for the loading's time structure: the DGP, the
    oracle's loading-gap term, and figure code must all read it from here.
    """
    u = np.asarray(u, dtype=float)
    theta = 2.0 * np.pi * u + LOADING_PHASE
    return np.stack((np.sin(theta), np.cos(theta)), axis=-1) / np.sqrt(2.0)


def loading_amplitudes(x: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """Unit amplitude columns ``amp_k = link_k(loc_k(X) + s_k * nu_k)``, ``(n, K)``.

    - ``amp_1 = 0.5 * (1 + tanh(0.8 + 0.6 X1 - 0.5 X2 + 0.15 nu_1)) in (0, 1)``:
      strictly positive sine amplitude, so every cohort carries a nonzero mean
      loading regardless of how its selection direction aligns with the
      amplitude index (no cohort-level cancellation).
    - ``amp_2 = tanh(1.2 X3 + 0.15 nu_2) in (-1, 1)``: signed, mean-zero cosine
      tilt -- a unit-specific phase shift whose cell-level mean varies with the
      cohorts' opposite-signed selection on ``X3``.

    Requires ``dim_x >= 3``.

    Contract relied on by the oracle (do not break it without updating
    ``sensitivity/oracle.py``): the loading is *linear* in these columns,
    ``L = gamma * amp @ loading_basis(u).T``, and each column is a bounded
    transform of an X-index plus *its own* independent ``N(0, 1)`` noise column
    ``nu_k``, independent of the confounder ``A`` and of treatment assignment
    given ``X``. Then ``E[dL * A | D, X] = gamma * (db @ E[amp | X]) *
    E[A | D, X]`` with the basis gap ``db``, and ``E[amp_k | X]`` is a 1-D
    Gauss-Hermite quadrature (:func:`expected_loading_amplitude`) for any link
    and location. Changing constants, links, X-directions, or the number of
    components here (and in :func:`loading_basis`) therefore requires no
    oracle changes; amplitudes depending on ``A``, non-additive or
    non-Gaussian noise, or a loading nonlinear in its random terms would.
    """
    amp_sin = 0.5 * (
        1.0 + np.tanh(0.8 + 0.6 * x[:, 0] - 0.5 * x[:, 1] + 0.15 * nu[..., 0])
    )
    amp_cos = np.tanh(1.2 * x[:, 2] + 0.15 * nu[..., 1])
    return np.stack((amp_sin, amp_cos), axis=-1)


def _compute_latent_loadings(
    x: np.ndarray,
    n_time_periods: int,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Bounded latent-factor loadings ``L = gamma * amp @ b(u).T`` and amplitudes.

    Draws one independent ``N(0, 1)`` noise column per amplitude component and
    assembles the loading from :func:`loading_amplitudes` and
    :func:`loading_basis`; ``|L_{i,t}| <= gamma`` by construction. Returns the
    ``(n, T)`` loading matrix and the ``(n, K)`` amplitude matrix (exported as
    ``loading_amp_{k}`` columns).
    """
    n_obs = x.shape[0]
    n_components = loading_basis(0.0).shape[-1]
    nu = np.random.normal(size=(n_obs, n_components))
    amplitudes = loading_amplitudes(x, nu)
    u = np.linspace(0.0, 1.0, n_time_periods)
    latent_loadings = gamma * amplitudes @ loading_basis(u).T
    return latent_loadings, amplitudes


def expected_loading_amplitude(x: np.ndarray, n_nodes: int = 64) -> np.ndarray:
    """Conditional mean amplitudes ``E[amp_k | X]``, shape ``(n, K)``.

    Generic Gauss-Hermite quadrature over the amplitude noise: evaluates
    :func:`loading_amplitudes` at each node (each amplitude column depends
    only on its own noise column, so a common node value per evaluation
    integrates every marginal correctly). Used by the oracle for the true
    short outcome model; stays valid unchanged under any in-family change to
    the loading (see the contract on :func:`loading_amplitudes`).
    """
    x = np.asarray(x, dtype=float)
    nodes, weights = hermegauss(n_nodes)
    weights = weights / np.sqrt(2.0 * np.pi)
    n_components = loading_basis(0.0).shape[-1]
    out = np.zeros((x.shape[0], n_components))
    for node, weight in zip(nodes, weights, strict=True):
        out += weight * loading_amplitudes(x, np.full((x.shape[0], n_components), node))
    return out


def counterfactual_ite(x1: np.ndarray, g: float, t_eval: float) -> np.ndarray:
    """Effect of adopting at cohort ``g``, evaluated at ``t_eval``, for any unit.

    ``Y_{t_eval}(g) - Y_{t_eval}(never treated)`` for a unit with raw covariate
    ``X1``. The exported ``y1 - y0`` gap evaluates the unit's *realized*
    adoption path -- identically zero for never-treated units -- whereas the
    cellwise estimands contrast "adopt at g" against "never treated" for every
    unit of the cell population, treated or not. This helper supplies that
    counterfactual: it mirrors the exposure arithmetic of
    :func:`make_confounded_did_data` (``delta_e = exposure_time +
    heterogeneity``) term by term, so on cohort-g units it reproduces the
    exported ``delta_e`` column (which defines ``y1 = y0 + delta_e``)
    bit-for-bit, and pre-treatment evaluations (``t_eval < g``) return 0
    (placebo cells).

    Assumes the focused configuration: ``time_type="float"`` (integer-coded
    periods, so exposure at ``t_eval`` is ``t_eval - g + 1``) and
    ``anticipation_periods=0``.
    """
    expo = np.maximum(float(t_eval) - float(g) + 1.0, 0.0)
    return expo + 0.1 * np.asarray(x1, dtype=float) * expo


def make_confounded_did_data(
    n_obs: int = 1000,
    dgp_type: int = 1,
    mu2: float = 0,
    gamma: float = 0,
    include_never_treated: bool = True,
    time_type: str = "datetime",
    assignment_method: str = "simultaneous",
    c: float = 0.0,
    dim_x: int = 4,
    xi: float = 0.75,
    n_periods: int = 5,
    anticipation_periods: int = 0,
    n_pre_treat_periods: int = 2,
    start_date: str = "2025-01",
    eps_scale: float = 5,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate staggered-adoption DiD data with bounded latent-factor confounding.

    Untreated potential outcomes are

        Y(0)_{i,t} = f_reg_t(X) + delta_t + eta_i + A_i * L_{i,t} + eps_{i,t},

    where the confounder ``A`` enters through a bounded two-component loading
    ``L_{i,t} = gamma * sum_k amp_{i,k} b_k(u_t)``, ``|L| <= gamma``: a positive
    sine amplitude driven by (X1, X2) and a signed, mean-zero cosine tilt driven
    by X3. The amplitudes are exported as ``loading_amp_{k}``;
    :func:`loading_amplitudes` and :func:`loading_basis` are the single source of
    truth for the loading.

    ``mu2`` sets the quasi-Gaussian long propensity
    ``p(X, A) = Phi((Phi^-1(p(X)) - mu A) / sqrt(1 - mu^2))`` with
    ``mu = sqrt(mu2)``. Group assignment is either simultaneous (multinomial
    odds against never-treated) or sequential (binary decisions group by group).
    The true short multinomial ``P(G = g | X)`` is exported as
    ``p_group_short_{j}``, ordered by adoption date with never-treated last;
    :func:`long_group_probabilities` maps it to long probabilities.

    Parameters
    ----------
    n_obs : int
        Units in the panel.
    dgp_type : int
        Feature design. Only 1 is supported: both indices read the observed X.
    mu2 : float
        Treatment-selection strength ``mu^2``, in [0, 0.5).
    gamma : float
        Scale of the loading process.
    include_never_treated : bool
        Whether to add a never-treated group.
    time_type : {"datetime", "float"}
        Type of the exported time index.
    assignment_method : {"simultaneous", "sequential"}
        How cohorts are drawn.
    c : float
        Toeplitz correlation between the covariates.
    dim_x, xi : int, float
        Covariate count and propensity-logit scale.
    n_periods, anticipation_periods, n_pre_treat_periods : int
        Panel length, anticipation shift, and periods before the first adoption.
    start_date : str
        First period, used only when ``time_type="datetime"``.
    eps_scale : float
        Standard deviation of the idiosyncratic error.
    seed : int, optional
        Seeds the global numpy RNG when given.

    Returns
    -------
    pd.DataFrame
        One row per unit-period, with ``X{j}``, ``loading_amp_{k}`` and
        ``p_group_short_{j}`` alongside the panel columns.
    """

    if seed is not None:
        np.random.seed(seed)

    if anticipation_periods > 0:
        n_periods += anticipation_periods

    expected_time_types = ("datetime", "float")
    if time_type not in expected_time_types:
        raise ValueError(
            f"time_type must be one of {expected_time_types}. Got {time_type}."
        )

    if dgp_type != 1:
        raise ValueError(f"dgp_type must be 1. Got {dgp_type}.")

    x = _generate_features(n_obs, c, dim_x=dim_x)
    features_ps = features_reg = x

    if time_type == "datetime":
        time_periods = np.array(
            [
                np.datetime64(start_date) + np.timedelta64(i, "M")
                for i in range(n_periods)
            ]
        )
        never_treated_value = np.datetime64("NaT")
    else:
        time_periods = np.arange(n_periods)
        never_treated_value = np.inf
    n_time_periods = len(time_periods)

    treatment_values = time_periods[time_periods >= time_periods[n_pre_treat_periods]]
    max_exposure = len(treatment_values)
    if include_never_treated:
        treatment_values = np.append(treatment_values, never_treated_value)
    n_treatment_groups = len(treatment_values)

    mu = np.sqrt(mu2)
    A = np.random.normal(0, 1, size=n_obs)

    if assignment_method == "simultaneous":
        d_index, p_group_short = _assign_treatment_simultaneous(
            features_ps, xi, n_treatment_groups, A, mu
        )
    elif assignment_method == "sequential":
        d_index, p_group_short = _assign_treatment_sequential(
            features_ps, xi, n_treatment_groups, A, mu
        )
    else:
        raise ValueError(
            "assignment_method must be 'simultaneous' or 'sequential'. "
            f"Got {assignment_method!r}."
        )

    time_effects = np.arange(n_time_periods)
    delta_t = np.tile(time_effects, (n_obs, 1))
    individual_effects = np.random.normal(loc=d_index, scale=1, size=n_obs)
    eta_i = np.tile(individual_effects, (n_time_periods, 1)).T

    epsilon = np.random.normal(loc=0, scale=eps_scale, size=(n_obs, n_time_periods))
    f_reg = _f_reg_time(features_reg, n_time_periods)

    latent_loading, loading_amplitude = _compute_latent_loadings(
        x=x,
        n_time_periods=n_time_periods,
        gamma=gamma,
    )
    latent_factor_effect = A[:, np.newaxis] * latent_loading

    exposure_pre_period = np.zeros((n_obs, n_pre_treat_periods))
    exposure_post_first_treatment = np.clip(
        np.arange(max_exposure) - d_index.reshape(-1, 1) + 1,
        a_min=0,
        a_max=None,
    )
    exposure_time = np.column_stack(
        (exposure_pre_period, exposure_post_first_treatment)
    )
    delta_e = exposure_time

    heterogeneity_x = 0.1 * x[:, 0]
    heterogeneity = heterogeneity_x.reshape(-1, 1) * exposure_time
    delta_e += heterogeneity

    y0 = f_reg + delta_t + eta_i + latent_factor_effect + epsilon
    y1 = y0 + delta_e

    is_exposed = exposure_time > 0
    y = y1 * is_exposed + y0 * ~is_exposed

    d = np.array([treatment_values[i] for i in d_index])
    d_matrix = np.tile(d, (n_time_periods, 1)).T
    id_matrix = np.tile(np.arange(n_obs), (n_time_periods, 1)).T
    time_matrix = np.tile(time_periods, (n_obs, 1))

    df = pd.DataFrame(
        {
            "id": id_matrix.flatten(),
            "y": y.flatten(),
            "y0": y0.flatten(),
            "y1": y1.flatten(),
            "d": d_matrix.flatten(),
            "t": time_matrix.flatten(),
            "A": np.tile(A, (n_time_periods, 1)).T.flatten(),
            "f_reg": f_reg.flatten(),
            "delta_t": delta_t.flatten(),
            "eta_i": eta_i.flatten(),
            "delta_e": delta_e.flatten(),
            "epsilon": epsilon.flatten(),
            "latent_loading": latent_loading.flatten(),
            "latent_factor_effect": latent_factor_effect.flatten(),
            **{f"X{i + 1}": x[:, i].repeat(n_time_periods) for i in range(dim_x)},
        }
    )

    for k in range(loading_amplitude.shape[1]):
        df[f"loading_amp_{k + 1}"] = loading_amplitude[:, k].repeat(n_time_periods)

    # True short group-membership probabilities P(G = g | X), ordered by
    # adoption date with never-treated last. Long probabilities for any
    # confounder value follow via `long_group_probabilities`.
    for j in range(p_group_short.shape[1]):
        df[f"p_group_short_{j + 1}"] = p_group_short[:, j].repeat(n_time_periods)

    if anticipation_periods > 0:
        df = df[df["t"] >= time_periods[anticipation_periods]]
        cutoff = time_periods[-(anticipation_periods + 1)]

        if time_type == "datetime":
            df = df[(df["d"] <= cutoff) | pd.isna(df["d"])]
            df["t"] = df["t"].apply(
                lambda value: value - pd.DateOffset(months=anticipation_periods)
            )
        else:
            # float panels encode never-treated as +inf (not NaN).
            df = df[(df["d"] <= cutoff) | np.isinf(df["d"])]
            df["t"] = df["t"] - anticipation_periods

    return df
