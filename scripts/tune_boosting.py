"""Offline LightGBM hyperparameter tuning for the nonlinear nuisance arm.

Tunes ONE shared parameter set per learner role -- ``ml_g`` (outcome
regression) and ``ml_m`` (cell propensity) -- and writes a committed JSON
cache consumed by the sweeps via the ``lgbm_params`` config key (loaded in
``simulation/coverage.py``, merged over the deterministic base in
``cellwise._make_learners``). ``DoubleMLDIDMulti`` clones a single configured
learner per role for every cell, so per-cell parameter sets are not
representable: only the *parameters* are shared, never a pooled model or
pooled data.

The objective evaluates a candidate parameter set by fitting **every
submodel separately on its own subsample** and averaging the resulting
scalar losses -- data is never concatenated across cells, arms, cohorts, or
panels:

- ``ml_g``: one regression task per (panel, cell ``(g, t_pre, t_eval)``,
  treatment arm) -- ``dY = y(t_eval) - y(t_pre)`` on the observed features of
  exactly that subsample; seeded 5-fold CV RMSE per task.
- ``ml_m``: one classification task per (panel, cohort) -- cohort-vs-
  never-treated membership on the observed features (cells of one cohort
  share (X, D), so duplicates are skipped); seeded stratified 5-fold CV
  log-loss (membership is imbalanced).

Each fold loss is normalized by its task's null-model loss -- the standard
deviation of the task's target for ``ml_g`` (RMSE of predicting the mean),
the Bernoulli entropy of the task's base rate for ``ml_m`` (log-loss of
predicting the marginal rate) -- so every loss is a scale-free fraction of
null and noisy/wide cells don't dominate. The trial score is the arithmetic
mean of these normalized fold losses; that mean is the only aggregation
step. These are precisely the nuisance regressions doubleml runs per cell
(g0 on controls, g1 on treated, m on the cell population); the only
simplification is a standalone seeded K-fold split instead of doubleml's
internal split.

Tasks are built on M independent panels drawn at the sweep configuration --
``mu2``, ``gamma``, ``eps_scale`` and the panel sizes all read from
``simulations/config/design.yaml``, never restated here -- with dedicated seeds
disjoint from the simulation seed streams. The observed feature columns are the
ones the estimator sees (``FEATURE_COLS``), for every ``dgp_type``. Every tuning
fit builds its kwargs through the exact consumption-time merge
(``cellwise._lgbm_role_kwargs``): the determinism keys
(``cellwise._LGBM_FORCED_KEYS``) are re-forced over any suggested values,
are not part of the search space, and are asserted absent from the written
cache. Optuna trials run sequentially with a fixed-seed multivariate TPE
sampler (parallel TPE consumes results in nondeterministic order and would
change the selected parameters between runs); the independent fold fits
inside a trial are parallelized with joblib instead (each fit
single-threaded and deterministic; the mean over an ordered task list does
not depend on scheduling).

``learning_rate`` is fixed at the design's ``tuning.learning_rate``, leaving
``n_estimators`` to carry the shrinkage budget. Trial 0 is the untuned config
at that rate; the untuned config itself is scored separately as
``objective_default``.

The written config is not simply the best trial, though: among trials
within one between-panel standard error of the best trial's objective, the
most regularized one is written (a deterministic ordering: smallest
``learning_rate * n_estimators`` shrinkage budget, then fewest
``num_leaves``, then largest ``min_child_samples``, then lowest trial
number) -- see :func:`_one_se_select`. This leans conservative in the
direction the sensitivity bounds want, and may select the starting trial
itself. The written JSON contains no timestamps: rerunning the script
reproduces it byte-identically.

The cache's ``meta`` block records the design it was tuned under (``dgp_type``,
``mu2``, ``gamma``, ``eps_scale``, ``assignment_method``, ``control_group``,
``n_obs``, ``feature_cols``). ``coverage._load_lgbm_params`` checks the fields
that determine what the learners are fitted on -- ``dgp_type``, ``mu2``,
``gamma``, ``n_obs`` -- so a cache tuned for one design cannot be applied
silently to another. ``assignment_method`` and ``control_group`` are recorded
for provenance but not checked: a cache holds *hyperparameters*, so the
simultaneous-tuned configs are reused for the sequential sweeps.

One cache is written per ``grid.n_obs`` rung of the design -- the learners are
tuned at every size they will face -- and its path comes from the design's own
``base.lgbm_params`` template, so the producer here and the consumer in
``coverage._resolve_lgbm_spec`` cannot drift apart. A bare run reproduces every
committed cache for one DGP; ``--n-obs`` narrows to a single rung.

Usage:
    uv run python scripts/tune_boosting.py
    uv run python scripts/tune_boosting.py --dgp 1 --n-obs 500 --n-jobs -2
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import optuna
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold

from did_sensitivity.dgps import DEFAULT_X_COLS, make_confounded_did_data
from did_sensitivity.sensitivity import cell_membership, cs_cell_grid
from did_sensitivity.sensitivity.utils import (
    _LGBM_FORCED_KEYS,
    _boosting_kwargs,
    _lgbm_role_kwargs,
)
from did_sensitivity.simulation import load_config
from did_sensitivity.simulation.coverage import _resolve_lgbm_spec

DEFAULT_DESIGN = Path("simulations/config/design.yaml")

# The learners are tuned on exactly the columns they face at estimation time.
# Shared with the harness so the two cannot diverge.
FEATURE_COLS = DEFAULT_X_COLS

# Shared by the search space and the enqueued starting trial.
_N_ESTIMATORS_BOUNDS = (50, 500)


def _null_loss(role: str, target: np.ndarray) -> float:
    """Null-model reference loss of one task, the per-task loss normalizer.

    ``ml_g``: RMSE of predicting the target mean (the target's std).
    ``ml_m``: log-loss of predicting the base rate (Bernoulli entropy).
    Deterministic function of the panel data alone -- no fits involved.
    """
    if role == "ml_g":
        scale = float(np.std(target))
        assert scale > 0.0, "degenerate regression task: constant dY"
        return scale
    p = float(np.mean(target))
    assert 0.0 < p < 1.0, "degenerate classification task: single class"
    return float(-(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)))


def _panel_tasks(dgp_type: int, seed: int, n_obs: int, design: dict):
    """Per-subsample learner tasks ``(features, target, null_loss)`` from one panel.

    Regression: one task per (cell, arm) -- the task's arrays contain only
    that arm's units of that cell. Classification: one task per cohort (the
    cohort + never-treated population with the membership indicator).
    """
    df = make_confounded_did_data(
        n_obs=n_obs,
        dgp_type=dgp_type,
        mu2=design["mu2"],
        gamma=design["gamma"],
        eps_scale=design["eps_scale"],
        time_type="float",
        assignment_method=design["assignment_method"],
        seed=seed,
    )
    static = df[df["t"] == df["t"].min()]
    d = static["d"].to_numpy()
    x = static[list(FEATURE_COLS)].to_numpy()
    y_wide = df.pivot(index="id", columns="t", values="y").loc[static["id"]]

    reg_tasks: list[tuple[np.ndarray, np.ndarray, float]] = []
    clf_tasks: list[tuple[np.ndarray, np.ndarray, float]] = []
    seen_cohorts: set[float] = set()
    for g, t_pre, t_eval in cs_cell_grid(df):
        # Never-treated controls regardless of the consumer's control group:
        # hyperparameters transfer, so `control_group` is deliberately not a
        # gating field of the tuned-cache provenance check.
        cell_treated, control = cell_membership(d, g, t_eval, "never_treated")
        in_cell = cell_treated | control
        treated = d[in_cell] == g
        dy = (y_wide[t_eval] - y_wide[t_pre]).to_numpy()[in_cell]
        x_cell = x[in_cell]
        for arm in (treated, ~treated):
            reg_tasks.append((x_cell[arm], dy[arm], _null_loss("ml_g", dy[arm])))
        if g not in seen_cohorts:  # cells of one cohort share (X, D)
            seen_cohorts.add(g)
            member = treated.astype(int)
            clf_tasks.append((x_cell, member, _null_loss("ml_m", member)))
    return reg_tasks, clf_tasks


def _cv_fit_score(role: str, params: dict, feat, target, train, test) -> float:
    """One submodel: fit on the task's train folds only, score its test fold."""
    # Runs inside the joblib worker; filter there, not at module level (workers
    # never re-execute this script's top level).
    warnings.filterwarnings(
        "ignore", message="X does not have valid feature names", category=UserWarning
    )
    if role == "ml_g":
        model = LGBMRegressor(**params).fit(feat[train], target[train])
        pred = model.predict(feat[test])
        return float(np.sqrt(mean_squared_error(target[test], pred)))
    model = LGBMClassifier(**params).fit(feat[train], target[train])
    pred = model.predict_proba(feat[test])[:, 1]
    return float(log_loss(target[test], pred, labels=[0, 1]))


def _objective(
    role: str, tuned: dict, tasks, folds: int, n_jobs: int, fold_seed: int
) -> tuple[float, list[float]]:
    """Normalized per-submodel fold losses: (overall mean, per-panel means).

    ``tasks`` are ``(panel, features, target, null_loss)``. The overall mean
    is the trial's objective; the per-panel means feed the 1-SE selection.
    """
    params = _lgbm_role_kwargs(0, {role: tuned}, role)  # consumption-time merge
    splitter = StratifiedKFold if role == "ml_m" else KFold
    kf = splitter(n_splits=folds, shuffle=True, random_state=fold_seed)
    jobs = [
        (panel, feat, target, norm, train, test)
        for panel, feat, target, norm in tasks
        for train, test in kf.split(feat, target)
    ]
    losses = Parallel(n_jobs=n_jobs)(
        delayed(_cv_fit_score)(role, params, feat, target, train, test)
        for _, feat, target, _, train, test in jobs
    )
    per_panel: dict[int, list[float]] = {}
    for loss, (panel, _, _, norm, _, _) in zip(losses, jobs, strict=True):
        per_panel.setdefault(panel, []).append(loss / norm)
    panel_means = [float(np.mean(per_panel[p])) for p in sorted(per_panel)]
    overall = float(np.mean([v for vals in per_panel.values() for v in vals]))
    return overall, panel_means


def _suggest(trial: optuna.Trial, role: str, learning_rate: float) -> dict:
    """Search space (regularization-focused; determinism keys never tuned)."""
    params = {
        "learning_rate": learning_rate,
        "n_estimators": trial.suggest_int(
            "n_estimators", *_N_ESTIMATORS_BOUNDS, log=True
        ),
        "num_leaves": trial.suggest_int("num_leaves", 4, 63, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.4, 1.0),
        "bagging_freq": 1,
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
    }
    if role == "ml_g":  # linear leaves suit the smooth index surfaces
        params["linear_tree"] = trial.suggest_categorical("linear_tree", [False, True])
    return params


def _start_trial_params(role: str, learning_rate: float) -> dict:
    """Trial 0 -- the untuned config at the fixed rate, shrinkage budget matched.

    Only the *suggested* params belong here; a fixed one would be ignored.
    """
    base = _boosting_kwargs(seed=0)
    n_estimators = round(base["learning_rate"] * base["n_estimators"] / learning_rate)
    low, high = _N_ESTIMATORS_BOUNDS
    assert low <= n_estimators <= high, (
        f"budget-matched n_estimators={n_estimators} falls outside "
        f"{_N_ESTIMATORS_BOUNDS} at learning_rate={learning_rate}"
    )
    params = {
        "n_estimators": n_estimators,
        "num_leaves": base["num_leaves"],
        "min_child_samples": base["min_child_samples"],
        "feature_fraction": 1.0,
        "bagging_fraction": 1.0,
        "lambda_l1": 1e-8,
        "lambda_l2": 1e-8,
    }
    if role == "ml_g":
        params["linear_tree"] = False
    return params


def _regularization_key(trial: optuna.trial.FrozenTrial) -> tuple:
    """Deterministic 'most regularized' ordering for the 1-SE candidate set.

    Smaller is more regularized: total shrinkage budget first, then fewer
    leaves, then larger ``min_child_samples`` (negated), then trial number
    to break exact ties reproducibly. Reads the recorded dict, not
    ``trial.params``, which omits whatever the space fixes.
    """
    p = trial.user_attrs["lgbm_params"]
    return (
        p["learning_rate"] * p["n_estimators"],
        p["num_leaves"],
        -p["min_child_samples"],
        trial.number,
    )


def _one_se_select(study: optuna.Study) -> tuple[optuna.trial.FrozenTrial, float]:
    """Most regularized trial within one between-panel SE of the best trial."""
    best = study.best_trial
    means = best.user_attrs["panel_means"]
    se = float(np.std(means, ddof=1) / np.sqrt(len(means))) if len(means) > 1 else 0.0
    cands = [t for t in study.trials if t.value <= best.value + se]
    return min(cands, key=_regularization_key), se


def _tune_role(
    role: str,
    tasks,
    trials: int,
    folds: int,
    n_jobs: int,
    seeds: dict,
    learning_rate: float,
):
    """One sequential seeded TPE study for a learner role: (best, meta)."""

    def run(trial: optuna.Trial) -> float:
        params = _suggest(trial, role, learning_rate)
        trial.set_user_attr("lgbm_params", params)  # the cache is written from this
        overall, panel_means = _objective(
            role, params, tasks, folds, n_jobs, seeds["fold"]
        )
        trial.set_user_attr("panel_means", panel_means)
        return overall

    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
    sampler = optuna.samplers.TPESampler(
        seed=seeds["sampler"], multivariate=True, group=False
    )
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.enqueue_trial(_start_trial_params(role, learning_rate))
    study.optimize(run, n_trials=trials)

    selected, se = _one_se_select(study)
    best = dict(selected.user_attrs["lgbm_params"])
    leaked = set(best) & set(_LGBM_FORCED_KEYS)
    assert not leaked, f"determinism keys leaked into the cache: {sorted(leaked)}"
    # The untuned base config (empty overlay), out of reach inside the space.
    objective_default, _ = _objective(role, {}, tasks, folds, n_jobs, seeds["fold"])
    meta = {
        "objective_best": study.best_value,
        "objective_selected": selected.value,
        "objective_default": objective_default,
        "objective_start": study.trials[0].value,
        "se_best": se,
        "best_trial_number": study.best_trial.number,
        "selected_trial_number": selected.number,
        "one_se_rule": "most regularized trial within one between-panel SE of "
        "the best: min learning_rate*n_estimators, then num_leaves, then "
        "-min_child_samples, then trial number",
    }
    return best, meta


def _tune_one(
    dgp: int,
    n_obs: int,
    design: dict,
    panels: int,
    folds: int,
    trials: int,
    seeds: dict,
    learning_rate: float,
    n_jobs: int,
    out: Path,
) -> None:
    """Tune both roles at one panel size and write that rung's cache."""
    panel_seeds = [int(seeds["panel_base"]) + i for i in range(1, panels + 1)]
    reg_tasks: list = []
    clf_tasks: list = []
    for p_idx, seed in enumerate(panel_seeds):
        reg, clf = _panel_tasks(dgp, seed, n_obs, design)
        reg_tasks += [(p_idx, *t) for t in reg]
        clf_tasks += [(p_idx, *t) for t in clf]

    payload: dict = {
        "meta": {
            "dgp_type": dgp,
            "n_obs": n_obs,
            "mu2": design["mu2"],
            "gamma": design["gamma"],
            "eps_scale": design["eps_scale"],
            "assignment_method": design["assignment_method"],
            "control_group": "never_treated",
            "feature_cols": list(FEATURE_COLS),
            "panel_seeds": panel_seeds,
            "n_trials": trials,
            "folds": folds,
            "sampler_seed": seeds["sampler"],
            "fold_seed": seeds["fold"],
            "learning_rate": learning_rate,
            "sampler": "TPESampler(multivariate=True, group=False)",
            "objective": "mean seeded K-fold CV loss over independent per-cell "
            "submodel fits, each fold loss normalized by the task's null-model "
            "loss (RMSE / target std for ml_g per cell x arm; log-loss / "
            "base-rate entropy for ml_m per cohort, stratified folds)",
            "search_space": "learning_rate fixed; n_estimators carries the "
            "shrinkage budget (see scripts/tune_boosting._suggest for the bounds)",
        }
    }
    for role, tasks in (("ml_g", reg_tasks), ("ml_m", clf_tasks)):
        print(
            f"[n={n_obs}] tuning {role}: {len(tasks)} tasks x {folds} folds "
            f"x {trials} trials",
            flush=True,
        )
        best, meta = _tune_role(
            role, tasks, trials, folds, n_jobs, seeds, learning_rate
        )
        payload[role] = best
        payload["meta"][role] = meta
        print(
            f"{role}: default {meta['objective_default']:.5f} "
            f"-> start {meta['objective_start']:.5f} "
            f"-> best {meta['objective_best']:.5f} "
            f"-> selected {meta['objective_selected']:.5f} "
            f"(trial {meta['selected_trial_number']}, se {meta['se_best']:.5f})  "
            f"{best}",
            flush=True,
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dgp", type=int, default=1, choices=(1,))
    parser.add_argument(
        "--design",
        type=Path,
        default=DEFAULT_DESIGN,
        help=f"shared design declaration (default {DEFAULT_DESIGN})",
    )
    parser.add_argument(
        "--assignment",
        default="simultaneous",
        choices=("simultaneous", "sequential"),
        help="assignment mechanism of the tuning panels; recorded in the cache meta "
        "for provenance. The default is normally right: hyperparameters transfer, so "
        "one simultaneous-tuned cache per DGP serves the sequential sweeps too",
    )
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument(
        "--panels",
        type=int,
        default=None,
        help="independent tuning panels; more give a tighter 1-SE threshold",
    )
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument(
        "--n-jobs", type=int, default=-2, help="joblib workers for the CV fits"
    )
    parser.add_argument(
        "--n-obs",
        type=int,
        default=None,
        help="tune this panel size only (default: every grid.n_obs rung of the "
        "design, one cache each)",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.design)
    base, tuning = config["base"], config["tuning"]
    design = {
        "mu2": base["mu2"],
        "gamma": base["gamma"],
        "eps_scale": base["eps_scale"],
        "assignment_method": args.assignment,
    }
    # The per-rep learners are tuned at every size they will face in the sweep.
    n_obs_values = (
        [args.n_obs]
        if args.n_obs is not None
        else [int(n) for n in config["grid"]["n_obs"]]
    )
    panels = args.panels if args.panels is not None else int(tuning["panels"])
    folds = args.folds if args.folds is not None else int(tuning["folds"])
    trials = args.trials if args.trials is not None else int(tuning["trials"])
    learning_rate = float(tuning["learning_rate"])
    seeds = {
        "sampler": int(tuning["sampler_seed"]),
        "fold": int(tuning["fold_seed"]),
        "panel_base": int(tuning["panel_seed_base"]),
    }
    if panels < 1:
        parser.error("--panels must be >= 1")
    if args.out is not None and len(n_obs_values) > 1:
        parser.error(
            f"--out names one file but {len(n_obs_values)} rungs are selected "
            f"({n_obs_values}); add --n-obs to pick one."
        )

    for n_obs in n_obs_values:
        # Producer and consumer share the design's own path template, so the
        # cache a sweep looks for is the one this script writes.
        out = args.out or Path(
            _resolve_lgbm_spec(
                base["lgbm_params"],
                {
                    "dgp_type": args.dgp,
                    "n_obs": n_obs,
                    "nuisance": "nonlinear",
                    "assignment_method": args.assignment,
                    "control_group": "never_treated",
                },
            )
        )
        _tune_one(
            args.dgp,
            n_obs,
            design,
            panels,
            folds,
            trials,
            seeds,
            learning_rate,
            args.n_jobs,
            out,
        )


if __name__ == "__main__":
    main()
