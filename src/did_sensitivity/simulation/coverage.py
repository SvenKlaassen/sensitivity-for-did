"""Coverage simulation for the sensitivity bounds.

A single harness :func:`simulate_coverage` checks that the cellwise and aggregated
sensitivity intervals cover the true (aggregated) target at about the nominal rate,
while the standard CI under-covers under confounding -- so the sensitivity bounds
visibly add value. :func:`run_simulation` drives it from a parsed YAML config.

The harness is estimand-keyed: ``estimand`` selects one or more of ATE/ATT/ATU,
all sharing one ``DoubleMLDIDMulti`` fit per repetition. The output is long
format -- an ``estimand`` column with one row per cell x estimand (cellwise) /
aggregation-unit x scheme x estimand (aggregated; a ``scheme`` column names the
doubleml aggregation, e.g. eventstudy or group). True targets come from the DGP's
:func:`~did_sensitivity.dgps.counterfactual_ite` (the effect of adopting at
cohort ``g``): the exported ``y1 - y0`` gap is the *realized*-path effect,
identically zero for never-treated units, so it cannot supply the control-side
counterfactual the ATE/ATU targets need.

Two calibration arms are supported via ``sensitivity_input``: ``"oracle"``
feeds the per-cell, per-estimand oracle values ``({e}_mu2, {e}_rho, cf_y)``;
``"posited"`` is the fully-posited practitioner view -- user-supplied scalars
``(mu2, rho, cf_y)`` applied to every cell and estimand.

Coverage is reported **one-sided** per endpoint -- separate ``*_lower_coverage``
(``target >= lower``) and ``*_upper_coverage`` (``target <= upper``) rates for both
the sensitivity and standard intervals -- so the side on which the standard CI
misses under confounding is visible (matching the previous implementation's
schema). Interval construction is unchanged (``z = ppf(level)``
one-sided per endpoint). Alongside, split lengths for the asymmetric sensitivity
interval and cross-rep bias/std of the short point estimate and the bounds are
reported.

Per repetition the panel is drawn once and ``DoubleMLDIDMulti`` is fitted **once**;
the cellwise and the aggregated bounds for every estimand are derived from that
single fit (via :func:`~did_sensitivity.sensitivity.fit_cellwise`), so the
expensive cross-fitting is never duplicated. The repetition loop is parallelised
with joblib (``n_jobs``); results reduce in submission order, so output is
byte-identical across ``n_jobs`` settings (the determinism contract).

The oracle sensitivity parameters, the true cell effects and the aggregation
weights are population constants, so the harness does not draw them: it reads the
committed artifacts under ``oracle_dir`` that
``scripts/compute_oracle_params.py`` produced on its large draw, checking each
against its ``.meta.yml`` provenance sidecar. The calibration inputs and the
coverage targets therefore cannot drift from the tables the paper reports.
"""

from __future__ import annotations

import itertools
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from ..dgps import DEFAULT_X_COLS, make_confounded_did_data
from ..sensitivity import fit_cellwise, normalize_sensitivity
from ..sensitivity.calibration import _normalize_estimands
from ..sensitivity.cellwise import _CELL_KEYS
from .config import oracle_stem, posited_to_scalars

__all__ = ["run_simulation", "simulate_coverage"]

#: Nuisance R2 columns of ``CellwiseResult.nuisance_r2``, averaged over repetitions.
_R2_COLS = ["r2_y_dx", "r2_d_x", "mcfadden"]


def _cover_len(
    theta_lower: np.ndarray,
    theta_upper: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    std_lower: np.ndarray,
    std_upper: np.ndarray,
    target: np.ndarray,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """One repetition's per-unit **one-sided** coverage indicators, split lengths,
    and the raw point-estimate/bound arrays for cross-rep bias/std.

    ``theta_lower``/``theta_upper`` are the bound point estimates (no CI); the short
    point estimate is their midpoint ``theta_s`` (the symmetric std CI is centred
    there). Returns ``(mean_arrays, raw_arrays)``:

    - ``mean_arrays`` are averaged across reps: the four one-sided coverage
      indicators (sensitivity lower/upper, standard lower/upper), then the split
      lengths (sensitivity lower/upper, standard half-length).
    - ``raw_arrays`` are stacked across reps for two-pass bias/std:
      ``(theta_s, theta_lower, theta_upper)``.
    """
    theta_s = 0.5 * (theta_lower + theta_upper)
    mean_arrays = (
        target >= lower,  # sensitivity_lower_coverage
        target <= upper,  # sensitivity_upper_coverage
        target >= std_lower,  # standard_lower_coverage
        target <= std_upper,  # standard_upper_coverage
        theta_s - lower,  # sensitivity_lower_length
        upper - theta_s,  # sensitivity_upper_length
        0.5 * (std_upper - std_lower),  # standard_ci_half_length
    )
    raw_arrays = (theta_s, theta_lower, theta_upper)
    return mean_arrays, raw_arrays


def _coverage_rep(
    rep_seed: int,
    *,
    kwargs: dict,
    n_obs: int,
    sens: dict[str, pd.DataFrame],
    estimands: list[str],
    x_cols: tuple[str, ...],
    control_group: str,
    r2_alpha_source: str,
    nuisance: str,
    lgbm_params: dict | None,
    level: float,
    schemes: list[str],
    cell_effects: dict[str, np.ndarray],
    agg_names: dict[str, list],
    agg_true_theta: dict[str, dict[str, np.ndarray]],
) -> tuple[
    list[tuple[tuple[tuple, tuple], list[tuple[tuple[tuple, tuple], np.ndarray]]]],
    np.ndarray,
]:
    """One repetition: draw a panel, fit **once**, derive all bounds per estimand.

    Picklable module-level worker for :func:`simulate_coverage`'s parallel loop.
    Draws a fresh panel at ``rep_seed`` and calls :func:`fit_cellwise` once with
    the full estimand sequence and the per-estimand sensitivity mapping; the
    returned result yields the cellwise ``.bounds`` and, per aggregation scheme,
    the aggregated ``.aggregate(...)`` from that single fit, read per estimand
    through the prefixed ``{e}_*`` columns. The first return value has, in
    ``estimands`` order, the
    cellwise ``(mean_arrays, raw_arrays)`` pair from :func:`_cover_len` (one-sided
    coverage + split lengths, and the raw ``theta_s``/bound arrays for bias/std)
    and, in ``schemes`` order, the aggregated pair with the per-unit
    ``sign_free`` indicator. The second one is the ``(n_cells, 3)`` array of the
    nuisance R2 (:data:`_R2_COLS`). Pure in its arguments, so it is reproducible in a
    loky worker (the DGP and the fit reseed their own RNGs from ``rep_seed``).
    """
    df_rep = make_confounded_did_data(n_obs=n_obs, seed=rep_seed, **kwargs)
    result = fit_cellwise(
        df_rep,
        sens,
        r2_alpha_source=r2_alpha_source,
        level=level,
        control_group=control_group,
        x_cols=x_cols,
        seed=rep_seed,
        nuisance=nuisance,
        lgbm_params=lgbm_params,
        estimand=estimands,
    )

    cw = result.bounds
    # Each scheme re-aggregates the same fit, aligned to the oracle unit order of
    # that scheme (matching agg_true_theta).
    ags = {
        s: result.aggregate(s, level=level).set_index("aggregation").loc[agg_names[s]]
        for s in schemes
    }

    out = []
    for e in estimands:
        p = e.lower() + "_"
        cw_arrays = _cover_len(
            cw[f"{p}theta_lower"].to_numpy(),
            cw[f"{p}theta_upper"].to_numpy(),
            cw[f"{p}ci_lower"].to_numpy(),
            cw[f"{p}ci_upper"].to_numpy(),
            cw[f"{p}std_ci_lower"].to_numpy(),
            cw[f"{p}std_ci_upper"].to_numpy(),
            cell_effects[e],
        )
        ag_arrays = [
            (
                _cover_len(
                    ag[f"{p}theta_lower"].to_numpy(),
                    ag[f"{p}theta_upper"].to_numpy(),
                    ag[f"{p}ci_lower"].to_numpy(),
                    ag[f"{p}ci_upper"].to_numpy(),
                    ag[f"{p}std_ci_lower"].to_numpy(),
                    ag[f"{p}std_ci_upper"].to_numpy(),
                    agg_true_theta[s][e],
                ),
                ag[f"{p}sign_free"].to_numpy(dtype=float),
            )
            for s, ag in ags.items()
        ]
        out.append((cw_arrays, ag_arrays))
    return out, result.nuisance_r2()[_R2_COLS].to_numpy()


def _matches(want, have) -> bool:
    """Compare one provenance field; floats within a tight relative tolerance."""
    if isinstance(want, float) or isinstance(have, float):
        return math.isclose(float(want), float(have), rel_tol=1e-9, abs_tol=0.0)
    return want == have


def _check_provenance(recorded: dict, expect: dict, path: str, kind: str) -> None:
    """Fail loudly when an artifact was produced under a different design.

    Only the fields present on *both* sides are compared, so a cache or table
    written before a provenance field existed still loads (the producer starts
    recording it, and the check tightens on the next regeneration).
    """
    bad = {
        key: (value, recorded[key])
        for key, value in expect.items()
        if key in recorded and not _matches(value, recorded[key])
    }
    if bad:
        detail = ", ".join(
            f"{key}: scenario {want!r} != {kind} {got!r}"
            for key, (want, got) in bad.items()
        )
        raise ValueError(
            f"{kind} {path!r} was produced under a different design ({detail}). "
            "Regenerate it for this configuration before running."
        )


#: Scenario fields a ``lgbm_params`` template may interpolate.
LGBM_SPEC_FIELDS = (
    "dgp_type",
    "n_obs",
    "nuisance",
    "assignment_method",
    "control_group",
)


def _resolve_lgbm_spec(spec: str | None, fields: dict) -> str | None:
    """Fill a ``lgbm_params`` path template with one scenario's design values.

    ``base.lgbm_params`` may name a template such as
    ``simulations/tuned/lgbm_dgp{dgp_type}_nonlinear_n{n_obs}.json``, so one
    config can sweep several ``dgp_type``/``n_obs`` rungs and each scenario reads
    the cache tuned for it. A literal path interpolates to itself.
    """
    if spec is None:
        return None
    try:
        return spec.format(**{k: fields[k] for k in LGBM_SPEC_FIELDS})
    except (KeyError, IndexError) as exc:
        raise ValueError(
            f"lgbm_params template {spec!r} uses an unknown placeholder ({exc}); "
            f"available fields are {list(LGBM_SPEC_FIELDS)}."
        ) from None


def _load_lgbm_params(spec: str | None, expect: dict | None = None) -> dict | None:
    """Resolve the optional ``lgbm_params`` base key (path to a tuned JSON).

    ``spec`` is a concrete path -- callers interpolate any template through
    :func:`_resolve_lgbm_spec` first. The committed cache (written by
    ``scripts/tune_boosting.py``) holds the per-role kwargs
    ``{"ml_g": {...}, "ml_m": {...}}`` plus a ``meta`` block; only the role
    entries are forwarded to the learners. When ``expect`` is given, the ``meta``
    block's design fields are checked against it first -- a cache tuned at a
    different ``dgp_type``/``mu2``/``gamma``/``n_obs``/``feature_cols`` was fitted
    on different data and must not be applied silently. Callers deliberately leave
    ``assignment_method``/``control_group`` out of ``expect``: the cache holds
    hyperparameters, which transfer across assignment mechanisms.
    """
    if spec is None:
        return None
    with open(spec, encoding="utf-8") as fh:
        payload = json.load(fh)
    missing = {"ml_g", "ml_m"} - set(payload)
    if missing:
        raise ValueError(
            f"lgbm_params file {spec!r} is missing keys {sorted(missing)}."
        )
    if expect:
        _check_provenance(payload.get("meta", {}), expect, spec, "tuned cache")
    return {role: payload[role] for role in ("ml_g", "ml_m")}


def _normalize_schemes(aggregation: str | list[str] | tuple[str, ...]) -> list[str]:
    """Aggregation schemes as a list; a single name is one scheme."""
    schemes = [aggregation] if isinstance(aggregation, str) else list(aggregation)
    if not schemes or len(set(schemes)) != len(schemes):
        raise ValueError(
            f"aggregation must name one or more distinct schemes, got {aggregation!r}."
        )
    return schemes


def _artifact_paths(oracle_dir: str | Path, stem: str, schemes: list[str]) -> dict:
    """Committed per-design artifact paths for one scenario.

    ``agg_weights`` maps each aggregation scheme to its weight table.
    """
    root = Path(oracle_dir)
    return {
        "oracle_params": root / f"oracle_params_{stem}.csv",
        "true_effects": root / f"true_effects_{stem}.csv",
        "agg_weights": {s: root / f"agg_weights_{stem}_{s}.csv" for s in schemes},
    }


def _load_artifact(path: Path, expect: dict, dtype: dict | None = None) -> pd.DataFrame:
    """Read a committed artifact after checking its provenance sidecar.

    A missing ``.meta.yml`` sidecar warns rather than raises: the oracle tables
    committed before sidecars existed must keep loading, and regenerating them
    costs hours. A sidecar that *is* present must agree with the scenario.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"missing population artifact {str(path)!r}. Generate it with "
            "`uv run python scripts/compute_oracle_params.py` (add --targets-only "
            "for the true-effect and aggregation-weight tables alone)."
        )
    sidecar = path.with_suffix(".meta.yml")
    if sidecar.exists():
        recorded = yaml.safe_load(sidecar.read_text(encoding="utf-8")) or {}
        _check_provenance(recorded, expect, str(path), "artifact")
    else:
        warnings.warn(
            f"no provenance sidecar {str(sidecar)!r} for {str(path)!r}; its design "
            "parameters cannot be verified against this scenario. Regenerate the "
            "artifact to record them.",
            UserWarning,
            stacklevel=3,
        )
    return pd.read_csv(path, dtype=dtype)


def _artifact_cells(frame: pd.DataFrame) -> list[tuple[float, float, float]]:
    """The DiD cell grid an artifact declares, in canonical sorted order."""
    cells = frame[_CELL_KEYS].drop_duplicates().to_numpy()
    return sorted((float(g), float(tp), float(te)) for g, tp, te in cells)


def _check_estimands(truth: pd.DataFrame, estimands: list[str], path: Path) -> None:
    """Fail loudly if the true-effect table lacks a requested estimand."""
    missing = set(estimands) - set(truth["estimand"])
    if missing:
        raise ValueError(
            f"true-effect artifact {str(path)!r} covers "
            f"{sorted(set(truth['estimand']))}, missing {sorted(missing)}."
        )


def _agg_weights_matrix(
    weights_df: pd.DataFrame, keys: list[tuple[float, float, float]], path: Path
) -> tuple[list, np.ndarray]:
    """Aggregation names (in stored order) and their weight matrix over ``keys``.

    The stored ``order`` is load-bearing: it is the ``aggregation_names`` sequence
    each repetition's aggregated frame is reindexed onto, so it is preserved here
    rather than re-derived by sorting.
    """
    if _artifact_cells(weights_df) != keys:
        raise ValueError(
            f"aggregation-weight artifact {str(path)!r} cells do not match the "
            "true-effect cell grid."
        )
    ordered = weights_df.sort_values("order")
    names = list(dict.fromkeys(ordered["aggregation"]))
    lookup = {
        (float(g), float(tp), float(te), name): float(w)
        for g, tp, te, name, w in ordered[
            [*_CELL_KEYS, "aggregation", "weight"]
        ].to_numpy()
    }
    weights = np.array(
        [[lookup[(*key, name)] for key in keys] for name in names], dtype=float
    )
    return names, weights


def _check_oracle_cells(
    oracle: pd.DataFrame, grid: list[tuple[float, float, float]], path: str
) -> None:
    """Fail loudly if a loaded oracle table's cells don't match the DGP grid."""
    have = {
        (float(g), float(tp), float(te)) for g, tp, te in oracle[_CELL_KEYS].to_numpy()
    }
    want = {(float(g), float(tp), float(te)) for g, tp, te in grid}
    if have != want:
        raise ValueError(
            f"oracle_csv {path!r} cells do not match the DGP grid "
            f"(missing {sorted(want - have)}, extra {sorted(have - want)})."
        )


def simulate_coverage(
    n_rep: int,
    n_obs: int,
    *,
    dgp_kwargs: dict,
    estimand: str | tuple[str, ...] | list[str] = "ATT",
    sensitivity_input: str = "oracle",
    posited: dict | None = None,
    r2_alpha_source: str = "from_mu2",
    aggregation: str | list[str] = "eventstudy",
    level: float = 0.90,
    control_group: str = "never_treated",
    nuisance: str = "linear",
    lgbm_params: dict | None = None,
    x_cols: tuple[str, ...] = DEFAULT_X_COLS,
    seed: int = 0,
    oracle_dir: str | Path = "results/oracle",
    n_jobs: int = 1,
    verbose: int = 0,
) -> dict[str, pd.DataFrame]:
    """Cellwise + aggregated coverage of the true targets, sharing one fit per rep.

    Reads the population constants -- the oracle sensitivity parameters, the true
    cell targets and the aggregation weights -- from the committed artifacts under
    ``oracle_dir``, then runs ``n_rep`` fresh panels. **No population sample is
    drawn here**: every population quantity is a provenance-checked artifact
    produced by ``scripts/compute_oracle_params.py`` on its large draw, so the
    calibration inputs and the coverage targets cannot drift from the tables the
    paper reports. For each panel a single ``DoubleMLDIDMulti`` is fitted and
    reused for the cellwise and the aggregated bounds of every requested estimand;
    coverage records the **one-sided** rates that the true target lies above each
    lower endpoint / below each upper endpoint, for both the sensitivity interval
    ``[ci_lower, ci_upper]`` and the standard interval.

    Parameters
    ----------
    n_rep, n_obs : int
        Repetitions and units per repetition panel.
    dgp_kwargs : dict
        Passed to :func:`make_confounded_did_data`; must include ``dgp_type``,
        ``mu2`` and ``gamma``. ``time_type`` is forced to ``"float"``;
        ``n_obs``/``seed`` are supplied here.
    estimand : str or sequence of str, default "ATT"
        Target estimand(s) in {"ATE", "ATT", "ATU"}, mirroring
        :func:`~did_sensitivity.sensitivity.fit_cellwise`. All estimands share
        the one fit per repetition; the output frames are long over estimands.
    sensitivity_input : {"oracle", "posited"}, default "oracle"
        Calibration arm. ``"oracle"`` feeds the per-cell, per-estimand oracle
        values (``{e}_mu2``, ``{e}_rho``, shared ``cf_y``). ``"posited"`` is the
        fully-posited practitioner view: the ``posited`` scalars replace the
        oracle values for **every** cell and estimand. Requires
        ``r2_alpha_source="from_mu2"``.
    posited : dict, optional
        Scalars for the posited arm, exactly the keys ``{"mu2", "rho",
        "cf_y"}``: the posited treatment-selection strength (typically the DGP
        ``mu2`` for the coherence check), the posited ``|rho|`` (``1.0`` is the
        worst case) and the posited outcome-side share ``R2_y``. Required when
        ``sensitivity_input="posited"``, ignored otherwise.
    r2_alpha_source : {"from_mu2", "from_r_mu2"}
        Treatment-side route forwarded to the bounds helpers.
    aggregation : str or list of str, default "eventstudy"
        doubleml aggregation scheme(s) for the aggregated bounds, from
        ``{"eventstudy", "group", "time"}``. Every scheme re-aggregates the same
        fit per repetition.
    level : float, default 0.90
        Confidence level for both intervals.
    control_group : {"never_treated", "not_yet_treated"}, default "never_treated"
        Forwarded to the repetition fits *and* to the artifact stem, so the
        targets and calibration inputs are the ones computed on this control
        group's cell populations -- matched by construction and checked against
        each artifact's provenance sidecar.
    nuisance : {"linear", "nonlinear"}, default "linear"
        Learner pair for ``g`` and ``m``, forwarded to the repetition fits.
        ``"linear"`` is correctly specified for DGP1.
    lgbm_params : dict, optional
        Tuned LightGBM kwargs per role (``{"ml_g": {...}, "ml_m": {...}}``),
        forwarded to every fit. Only valid with ``nuisance="nonlinear"``.
    x_cols : tuple of str
        Covariate columns for the nuisances.
    seed : int, default 0
        Master seed; repetition ``r`` uses ``seed + r + 1`` (data and fit), so the
        result is deterministic.
    oracle_dir : str or pathlib.Path, default "results/oracle"
        Directory holding the committed per-design artifacts, resolved by the
        :func:`~did_sensitivity.simulation.config.oracle_stem` convention from
        ``(dgp_type, assignment_method, control_group)``:
        ``true_effects_{stem}.csv`` and ``agg_weights_{stem}_{scheme}.csv`` per
        aggregation scheme (both arms), plus ``oracle_params_{stem}.csv`` (oracle
        arm only). Each is checked against its ``.meta.yml`` sidecar; all must
        cover the DGP cell grid and the requested estimands.
    n_jobs : int, default 1
        Repetition-loop parallelism (joblib, loky backend). ``1`` is serial;
        ``-1`` uses all cores. The ordered reduction keeps the output
        byte-identical across ``n_jobs`` settings.
    verbose : int, default 0
        joblib verbosity for the repetition loop (progress lines on stderr,
        e.g. ``5`` for periodic "Done N tasks" reports). Console-only -- the
        returned frames are unaffected.

    Returns
    -------
    dict
        ``{"cellwise": DataFrame, "aggregated": DataFrame, "nuisance_r2":
        DataFrame}``. The first two are in long format: an
        ``estimand`` column (blocks in the requested order) with one row per
        cell x estimand (``estimand, g, t_pre, t_eval`` + the columns below) /
        aggregation-unit x scheme x estimand (``estimand, scheme, aggregation`` +
        the same columns, scheme blocks in the requested order within each
        estimand). Both carry, per unit:

        - one-sided coverage rates ``sensitivity_lower_coverage``,
          ``sensitivity_upper_coverage``, ``standard_lower_coverage``,
          ``standard_upper_coverage`` (means over reps);
        - split lengths ``sensitivity_lower_length``, ``sensitivity_upper_length``
          (asymmetric bound interval, relative to the short point estimate) and
          ``standard_ci_half_length``;
        - cross-rep bias/std of the short point estimate and the two bounds:
          ``theta_s_bias``/``theta_s_std``, ``sensitivity_lb_bias``/``_std``,
          ``sensitivity_ub_bias``/``_std`` (bias against the population target,
          ``std`` is the population std over reps);
        - ``n_rep``.

        The aggregated frame also carries ``sign_free_share``, the share of
        repetitions whose endpoint CIs use the sign-free variance.

        ``nuisance_r2`` has one row per cell with the mean and the std over reps
        of the cross-fitted nuisance R2
        (:meth:`~did_sensitivity.sensitivity.CellwiseResult.nuisance_r2`).
    """
    estimands = _normalize_estimands(estimand)
    schemes = _normalize_schemes(aggregation)
    if sensitivity_input not in ("oracle", "posited"):
        raise ValueError(
            "sensitivity_input must be 'oracle' or 'posited', "
            f"got {sensitivity_input!r}."
        )
    if sensitivity_input == "posited":
        if r2_alpha_source != "from_mu2":
            raise ValueError(
                "sensitivity_input='posited' posits the scalar mu2, so it requires "
                f"r2_alpha_source='from_mu2' (got {r2_alpha_source!r})."
            )
        scalars = posited_to_scalars(posited)
    kwargs = {k: v for k, v in dgp_kwargs.items() if k not in ("n_obs", "seed")}
    kwargs["time_type"] = "float"
    assignment_method = kwargs.get("assignment_method", "simultaneous")

    # --- Population constants: read from the committed artifacts, never drawn. ---
    if verbose:
        print(
            f"  loading population artifacts from {oracle_dir}, "
            f"{len(estimands)} estimand(s)",
            flush=True,
        )
        tic = time.perf_counter()
    expect = {
        "dgp_type": int(kwargs["dgp_type"]),
        "assignment_method": assignment_method,
        "control_group": control_group,
        "mu2": float(kwargs["mu2"]),
        "gamma": float(kwargs["gamma"]),
        "eps_scale": float(kwargs["eps_scale"]),
    }
    stem = oracle_stem(expect["dgp_type"], assignment_method, control_group)
    paths = _artifact_paths(oracle_dir, stem, schemes)

    truth = _load_artifact(paths["true_effects"], expect)
    # doubleml's aggregation_names are opaque *string* labels ('-3.0', not -3.0)
    # and each repetition's frame is reindexed onto them, so the stored labels must
    # survive the CSV round-trip verbatim -- pandas would infer float64 and the
    # `.loc` alignment would miss. Numeric casts happen at the point of use
    # (visualization/bounds.py), never here.
    weights_dfs = {
        s: _load_artifact(
            path, {**expect, "aggregation": s}, dtype={"aggregation": str}
        )
        for s, path in paths["agg_weights"].items()
    }
    # The cell grid is the artifact's own -- deterministic, and (unlike deriving it
    # from a fresh draw) it cannot miss a rare cohort.
    grid = _artifact_cells(truth)
    _check_estimands(truth, estimands, paths["true_effects"])

    # Sensitivity inputs by arm: the posited arm broadcasts user scalars (needs no
    # oracle table at all), the oracle arm reads the committed per-cell values.
    if sensitivity_input == "posited":
        sens = {
            e: normalize_sensitivity(scalars, grid, r2_alpha_source=r2_alpha_source)
            for e in estimands
        }
    else:
        oracle = _load_artifact(paths["oracle_params"], expect)
        _check_oracle_cells(oracle, grid, str(paths["oracle_params"]))
        sens = {
            e: normalize_sensitivity(
                oracle, grid, r2_alpha_source=r2_alpha_source, estimand=e
            )
            for e in estimands
        }

    # Cellwise true effects in the canonical (g, t_pre, t_eval) order -- identical
    # to the sort the cellwise bounds apply, so per-rep arrays align by position.
    keys = sorted(grid)
    effect_maps = {
        e: dict(
            zip(
                zip(block["g"], block["t_eval"], strict=True),
                block["theta"],
                strict=True,
            )
        )
        for e, block in truth.groupby("estimand")
    }
    cell_effects = {
        e: np.array([effect_maps[e][(k[0], k[2])] for k in keys]) for e in estimands
    }

    # Aggregated true targets per scheme: the population convex combos
    # sum_k w_k theta_k over the committed weights (estimand-independent
    # group-time membership shares), kept in the artifact's stored `order` -- the
    # sequence each repetition's aggregated frame is reindexed onto.
    agg_names, agg_true_theta = {}, {}
    for s in schemes:
        names, weights = _agg_weights_matrix(
            weights_dfs[s], keys, paths["agg_weights"][s]
        )
        agg_names[s] = names
        agg_true_theta[s] = {e: weights @ cell_effects[e] for e in estimands}
    if verbose:
        print(
            f"  artifacts loaded in {time.perf_counter() - tic:.1f}s; "
            f"starting {n_rep} repetitions",
            flush=True,
        )

    # --- Repetitions: parallel fan-out, ordered reduction (determinism). ---
    results = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_coverage_rep)(
            seed + r + 1,
            kwargs=kwargs,
            n_obs=n_obs,
            sens=sens,
            estimands=estimands,
            x_cols=x_cols,
            control_group=control_group,
            r2_alpha_source=r2_alpha_source,
            nuisance=nuisance,
            lgbm_params=lgbm_params,
            level=level,
            schemes=schemes,
            cell_effects=cell_effects,
            agg_names=agg_names,
            agg_true_theta=agg_true_theta,
        )
        for r in range(n_rep)
    )

    es_pairs = [(e, s) for e in estimands for s in schemes]
    cw_acc = {e: [np.zeros(len(keys)) for _ in range(7)] for e in estimands}
    ag_acc = {
        (e, s): [np.zeros(len(agg_names[s])) for _ in range(7)] for e, s in es_pairs
    }
    ag_sign_free = {(e, s): np.zeros(len(agg_names[s])) for e, s in es_pairs}
    cw_raw = {e: [[], [], []] for e in estimands}  # (theta_s, lower, upper) stacks
    ag_raw = {pair: [[], [], []] for pair in es_pairs}
    for rep, _ in results:  # joblib preserves order
        for e, ((cw_mean, cw_r), ag_reps) in zip(estimands, rep, strict=True):
            for acc, part in zip(cw_acc[e], cw_mean, strict=True):
                acc += part
            for stack, part in zip(cw_raw[e], cw_r, strict=True):
                stack.append(part)
            for s, ((ag_mean, ag_r), sign_free) in zip(schemes, ag_reps, strict=True):
                for acc, part in zip(ag_acc[e, s], ag_mean, strict=True):
                    acc += part
                for stack, part in zip(ag_raw[e, s], ag_r, strict=True):
                    stack.append(part)
                ag_sign_free[e, s] += sign_free

    cw_frames, ag_frames = [], []
    for e in estimands:
        cw_out = pd.DataFrame(keys, columns=_CELL_KEYS)
        cw_out.insert(0, "estimand", e)
        _finalize(cw_out, cw_acc[e], cw_raw[e], cell_effects[e], n_rep)
        cw_frames.append(cw_out)
        for s in schemes:
            ag_out = pd.DataFrame(
                {"estimand": e, "scheme": s, "aggregation": agg_names[s]}
            )
            _finalize(ag_out, ag_acc[e, s], ag_raw[e, s], agg_true_theta[s][e], n_rep)
            ag_out["sign_free_share"] = ag_sign_free[e, s] / n_rep
            ag_frames.append(ag_out)

    r2_reps = np.stack([r2 for _, r2 in results])  # (n_rep, n_cells, n_cols)
    r2_out = pd.DataFrame(keys, columns=_CELL_KEYS)
    for j, col in enumerate(_R2_COLS):
        r2_out[f"{col}_mean"] = r2_reps[:, :, j].mean(axis=0)
        r2_out[f"{col}_std"] = r2_reps[:, :, j].std(axis=0)
    r2_out["n_rep"] = n_rep

    return {
        "cellwise": pd.concat(cw_frames, ignore_index=True),
        "aggregated": pd.concat(ag_frames, ignore_index=True),
        "nuisance_r2": r2_out,
    }


def _finalize(
    out: pd.DataFrame,
    mean_acc: list[np.ndarray],
    raw: list[list[np.ndarray]],
    target: np.ndarray,
    n_rep: int,
) -> None:
    """Attach the coverage/length/bias/std columns to ``out`` in place.

    ``mean_acc`` holds the summed one-sided coverage + split-length arrays (means
    over reps); ``raw`` holds the per-rep ``(theta_s, theta_lower, theta_upper)``
    stacks for two-pass bias/std against the population ``target``.
    """
    out["sensitivity_lower_coverage"] = mean_acc[0] / n_rep
    out["sensitivity_upper_coverage"] = mean_acc[1] / n_rep
    out["standard_lower_coverage"] = mean_acc[2] / n_rep
    out["standard_upper_coverage"] = mean_acc[3] / n_rep
    out["sensitivity_lower_length"] = mean_acc[4] / n_rep
    out["sensitivity_upper_length"] = mean_acc[5] / n_rep
    out["standard_ci_half_length"] = mean_acc[6] / n_rep

    theta_s, lb, ub = (np.vstack(stack) for stack in raw)  # (n_rep, n_units) each
    out["theta_s_bias"] = theta_s.mean(axis=0) - target
    out["theta_s_std"] = theta_s.std(axis=0)
    out["sensitivity_lb_bias"] = lb.mean(axis=0) - target
    out["sensitivity_lb_std"] = lb.std(axis=0)
    out["sensitivity_ub_bias"] = ub.mean(axis=0) - target
    out["sensitivity_ub_std"] = ub.std(axis=0)

    # Identity diagnostic: the set is symmetric about the short parameter
    # (theta_lower/upper = theta_s -/+ bias), so half its width is the sensitivity
    # bias term. Under oracle inputs the truth lies on an endpoint, i.e. the
    # midpoint bias equals the half-width and the ratio hits 1.
    half_width = 0.5 * (ub.mean(axis=0) - lb.mean(axis=0))
    out["sens_half_width"] = half_width
    out["bias_over_half_width"] = np.where(
        half_width > 0, np.abs(out["theta_s_bias"]) / half_width, np.nan
    )
    out["n_rep"] = n_rep


def _expand_grid(grid: dict) -> list[dict]:
    """Cartesian product of a ``{name: [values]}`` grid into scenario dicts."""
    if not grid:
        return [{}]
    keys = list(grid)
    return [
        dict(zip(keys, vals, strict=True))
        for vals in itertools.product(*(grid[k] for k in keys))
    ]


def expand_scenarios(config: dict) -> list[dict]:
    """Expand a parsed config to the scenario dicts :func:`run_simulation` runs.

    Cartesian product of the ``grid`` block, minus invalid cells: the posited
    arm posits the scalar ``mu2``, which only feeds the ``from_mu2`` route, so
    ``sensitivity_input="posited"`` x ``r2_alpha_source="from_r_mu2"`` is
    dropped.
    """
    base = config.get("base", {})
    return [
        scen
        for scen in _expand_grid(config.get("grid", {}))
        if not (
            scen.get("sensitivity_input", base.get("sensitivity_input", "oracle"))
            == "posited"
            and scen.get("r2_alpha_source", "from_mu2") != "from_mu2"
        )
    ]


def run_simulation(config: dict, progress: bool = False) -> dict[str, pd.DataFrame]:
    """Run the coverage study described by a parsed YAML ``config``.

    The config has a ``base`` block of scalar defaults and a ``grid`` block of
    lists; the grid is expanded to the cartesian product of scenarios. For each
    scenario :func:`simulate_coverage` is run and its cellwise/aggregated frames
    are tagged with the scenario columns, then concatenated across scenarios.
    ``progress=True`` prints a banner + elapsed wall time per scenario and turns
    on joblib's repetition progress (``verbose=5``); console-only, the returned
    frames and written CSVs are unaffected (determinism contract).

    ``base`` keys: ``n_rep, seed_master, mu2, gamma, eps_scale, level,
    aggregation (scheme name or list), estimand (name or list), posited (mapping with
    ``mu2, rho, cf_y``), nuisance, lgbm_params (optional path -- or path
    template, see :func:`_resolve_lgbm_spec` -- to a tuned LightGBM JSON from
    ``scripts/tune_boosting.py``; applied to nonlinear scenarios only, and
    checked against the scenario's design), oracle_dir
    (directory of the committed population artifacts every scenario reads),
    n_jobs`` (and any scenario default). The design values come from
    ``simulations/config/design.yaml`` via the ``extends:`` merge -- see
    :func:`~did_sensitivity.simulation.config.load_config`.
    ``grid`` keys: ``dgp_type, assignment_method, control_group, nuisance,
    n_obs, sensitivity_input, r2_alpha_source``. ``r2_alpha_source`` is
    grid-only (default ``"from_mu2"``; a ``base`` entry is ignored). The
    product cell ``sensitivity_input="posited"`` x
    ``r2_alpha_source="from_r_mu2"`` is dropped from the expanded grid (the
    posited arm posits the scalar ``mu2``, which only feeds the ``from_mu2``
    route).

    ``seed_master`` flows from the config to every harness ``seed=`` argument, so
    reruns are deterministic (the determinism contract).

    Returns
    -------
    dict
        ``{"cellwise_coverage": DataFrame, "aggregated_coverage": DataFrame,
        "nuisance_r2": DataFrame}``.
    """
    base = config["base"]
    scenarios = expand_scenarios(config)
    seed = int(base["seed_master"])
    n_jobs = int(base.get("n_jobs", 1))
    lgbm_spec = base.get("lgbm_params")
    oracle_dir = base["oracle_dir"]

    cell_frames: list[pd.DataFrame] = []
    agg_frames: list[pd.DataFrame] = []
    r2_frames: list[pd.DataFrame] = []
    for i, scen in enumerate(scenarios, 1):
        if progress:
            print(f"[{i}/{len(scenarios)}] {scen}", flush=True)
            tic = time.perf_counter()
        dgp_type = scen.get("dgp_type", base.get("dgp_type"))
        assignment_method = scen.get(
            "assignment_method", base.get("assignment_method", "simultaneous")
        )
        dgp_kwargs = {
            "dgp_type": dgp_type,
            "mu2": base["mu2"],
            "gamma": base["gamma"],
            "eps_scale": base["eps_scale"],
            "assignment_method": assignment_method,
        }
        control_group = scen.get(
            "control_group", base.get("control_group", "never_treated")
        )
        nuisance = scen.get("nuisance", base.get("nuisance", "linear"))
        n_obs = int(scen.get("n_obs", base.get("n_obs")))
        # The tuned cache is resolved and re-checked per scenario: one config may
        # sweep several dgp_types and sample sizes while declaring a single path
        # template, and only this scenario knows which design the learners will
        # actually face. Only the fields that change what the learners *are fitted
        # on* are checked -- `assignment_method` and `control_group` are recorded
        # in the cache meta but deliberately NOT checked: a cache holds
        # hyperparameters, so one tuned under simultaneous assignment is a valid
        # (at worst mildly suboptimal) choice for the sequential sweeps, which
        # reuse it by design.
        lgbm_params = None
        if nuisance == "nonlinear":
            lgbm_params = _load_lgbm_params(
                _resolve_lgbm_spec(
                    lgbm_spec,
                    {
                        "dgp_type": int(dgp_type),
                        "n_obs": n_obs,
                        "nuisance": nuisance,
                        "assignment_method": assignment_method,
                        "control_group": control_group,
                    },
                ),
                expect={
                    "dgp_type": int(dgp_type),
                    "mu2": float(base["mu2"]),
                    "gamma": float(base["gamma"]),
                    "n_obs": n_obs,
                    "feature_cols": list(DEFAULT_X_COLS),
                },
            )
        res = simulate_coverage(
            n_rep=int(base["n_rep"]),
            n_obs=n_obs,
            dgp_kwargs=dgp_kwargs,
            estimand=base.get("estimand", "ATT"),
            sensitivity_input=scen.get(
                "sensitivity_input", base.get("sensitivity_input", "oracle")
            ),
            posited=base.get("posited"),
            r2_alpha_source=scen.get("r2_alpha_source", "from_mu2"),
            aggregation=base.get("aggregation", "eventstudy"),
            level=float(base["level"]),
            control_group=control_group,
            nuisance=nuisance,
            lgbm_params=lgbm_params,
            seed=seed,
            oracle_dir=oracle_dir,
            n_jobs=n_jobs,
            verbose=5 if progress else 0,
        )
        if progress:
            print(
                f"[{i}/{len(scenarios)}] done in {time.perf_counter() - tic:.1f}s",
                flush=True,
            )
        scen_cols = list(scen)
        pairs = (
            (res["cellwise"], cell_frames),
            (res["aggregated"], agg_frames),
            (res["nuisance_r2"], r2_frames),
        )
        for frame, bucket in pairs:
            tagged = frame.assign(**scen)
            ordered = scen_cols + [c for c in tagged.columns if c not in scen_cols]
            bucket.append(tagged[ordered])

    return {
        "cellwise_coverage": pd.concat(cell_frames, ignore_index=True),
        "aggregated_coverage": pd.concat(agg_frames, ignore_index=True),
        "nuisance_r2": pd.concat(r2_frames, ignore_index=True),
    }
