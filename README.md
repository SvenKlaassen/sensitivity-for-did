# sensitivity-for-did

Replication code for *Sensitivity Analysis for Treatment Effect Varieties with
Application to Difference-in-Differences*
([arXiv:2612.31299](https://arxiv.org/abs/2612.31299)). The package implements
omitted-variable-bias sensitivity bounds for staggered-adoption
difference-in-differences estimands (ATE / ATT / ATU) under unobserved confounding
(Python package `did_sensitivity`),
plus the Monte Carlo coverage study reported in the paper: confounded DGP →
oracle sensitivity parameters → cellwise and aggregated bounds →
coverage simulation → figures and tables. The empirical application to
hospitalizations and out-of-pocket medical spending is in
[`applications/dobkin/`](applications/dobkin/).

## Data availability

**Simulation study.** No external data are used. Every dataset is simulated by the
package itself (`did_sensitivity.dgps`) from seeds fixed in the simulation configs, so
all inputs are generated on demand.

**Application.** It uses person-level data of the Health and Retirement Study (HRS): the
RAND HRS data, Version O (Chien et al. 2015), in the replication files of Dobkin et al.
(2018, <https://doi.org/10.3886/E116186V1>) and Ahrens et al. (2026,
<https://doi.org/10.1257/jel.20261758>). These data are subject to the HRS conditions of
use and are **not included in this repository**.
[`applications/dobkin/data/README.md`](applications/dobkin/data/README.md) explains how to
obtain them, how to create the two datasets, and how to check them. The aggregate results
of the application (`applications/dobkin/**/tables/`) are committed, so its LaTeX tables
can be reproduced without the data. The HRS is sponsored by the National Institute on
Aging (grant number NIA U01AG009740) and conducted by the University of Michigan.

Three sets of generated outputs are committed for
convenience, because regenerating them is expensive or they feed the paper directly:

- `results/oracle/oracle_params_dgp1[_seq]_{nt,nyt}.csv` — the oracle sensitivity
  parameters and the population R² of the observed variables, one per design cell
  (assignment mechanism × control group; `seq` = sequential, `nt`/`nyt` =
  never-/not-yet-treated control; regenerate in ~35–45 minutes, see below).
- `results/sweep_dgp1[_seq][_nyt]/` — the production sweep outputs: two coverage
  CSVs, the R² of the cross-fitted learners (`nuisance_r2.csv`) and the run
  metadata (regenerate in hours, see below).
- `tables/` and `figures/` — the paper-facing LaTeX tables and plots rendered
  from the above (regenerate in minutes, see below).

## Computational requirements

- **Software.** Python 3.13 (pinned in `.python-version`) and
  [`uv`](https://docs.astral.sh/uv/). All package dependencies are locked in
  `uv.lock`; `uv sync` recreates the exact environment, including `doubleml`
  (release 0.11.5 from PyPI, pinned exactly in `pyproject.toml`) and `catboost`
  for the application. Everything in Python runs identically on Linux, macOS, and
  Windows. One optional step, the comparison of the application with Rambachan and Roth
  (2023), needs R 4.6 in addition. Its packages (`did` 2.5.1, `HonestDiD` 0.2.8 and their
  dependencies, from the CRAN snapshot of 2026-11-30) are locked with
  [`renv`](https://rstudio.github.io/renv/) in
  `applications/dobkin/never_hosp/honestdid/renv.lock`. It was run on Windows only. On
  Linux, some of these packages may need the system libraries GLPK and GMP.
- **Controlled randomness.** A single `seed_master` in each YAML config flows to
  every RNG. Reruns are **byte-identical** at the CSV level, including under
  parallelism (the repetition loop uses an ordered reduction, so results do not
  depend on `n_jobs`). Run timestamps live only in `metadata.yml`, never in the
  determinism-checked CSVs. The one exception is the R step of the application: its
  estimates can differ in the last digits between R sessions, and the solver turns this
  into differences of up to 0.3 dollars in the confidence sets for `M = 0`.
- **Hardware / runtime.** Any modern machine; peak memory ~0.5 GB (the oracle's
  group quadrature at the 500,000-unit draw). Approximate runtimes: test suite and
  smoke study a few minutes each (single core); oracle tables ~35–45 minutes for all
  four stems (~10 min each); tables under a minute; the two figure notebooks
  ~10 minutes (`example_bounds.ipynb` ~2–3 min, `qg_calibration_curves.ipynb`
  ~8 min); each of the four production sweeps
  (`sweep_dgp1{,_nyt,_seq,_seq_nyt}.yaml`: 8 scenarios × 2000 repetitions, over
  both sample-size rungs) takes **about one to two hours**
  on a 24-core machine (`n_jobs: -2` = all cores but one). The n = 500 rung is a
  small fraction of that — fitting cost scales with the panel size, so it adds
  far less than it doubles. The six Python notebooks of the application take
  about 5 minutes in total, the R notebook about 11 minutes (8 cores).

## Instructions to replicators

All commands are run from the repository root. The production sweeps (step 5) are
the only long step; their outputs are committed, so step 6 can be run directly
from a fresh clone to reproduce the paper figures and tables without re-running
them.

```bash
# 0. Get the code.
git clone https://github.com/SvenKlaassen/sensitivity-for-did.git
cd sensitivity-for-did

# 1. Create the locked environment (installs Python 3.13 if needed).
uv sync

# 2. Verify the installation.
uv run pytest

# 2b. Optional local replication check (~5 min, single core): runs the tests,
#     runs the smoke study twice and checks that its CSVs are byte-identical, and
#     re-renders every committed LaTeX table in tables/ from the committed results
#     and checks that it matches (up to line endings). Prints PASS/FAIL per step.
uv run python scripts/check_replication.py

# 3. Smoke study (~2 min) -> results/smoke/. Determinism check: run it twice;
#    the CSVs must be byte-identical.
uv run python scripts/run_sweep.py --config simulations/config/smoke.yaml

# 4. Population artifacts -> results/oracle/{oracle_params,true_effects,agg_weights}_*
#    (+ the paper-facing LaTeX rendering -> tables/oracle/)
#    The sweeps READ these, so they come first. Closed-form oracle at
#    n = 500,000: ~35–45 min for all four stems; committed, so this can be skipped
#    on a fresh clone. See "Oracle sensitivity parameters" below.
uv run python scripts/compute_oracle_params.py

# 5. FULL production sweeps (~1-2 h EACH) -> results/sweep_dgp1{,_nyt,_seq,_seq_nyt}/
#    (overwrites the committed CSVs with byte-identical content). Each sweep
#    covers the eventstudy and group aggregations and also writes the R2 of the
#    cross-fitted learners (nuisance_r2.csv).
for s in sweep_dgp1 sweep_dgp1_nyt sweep_dgp1_seq sweep_dgp1_seq_nyt; do
  uv run python scripts/run_sweep.py --config simulations/config/$s.yaml
done

# 6. Cellwise and aggregated coverage tables, one subdirectory per sample-size
#    rung -> tables/<sweep>/n{500,5000}/
for s in sweep_dgp1 sweep_dgp1_nyt sweep_dgp1_seq sweep_dgp1_seq_nyt; do
  uv run python scripts/generate_coverage_tables.py --results results/$s
done

# Cross-design tables -> tables/summary/: coverage summary
# (coverage_summary_n{500,5000}.tex) and R2 of the observed variables
# (covariate_r2_{dgp1_nt,dgp1_seq_nt}.tex)
uv run python scripts/generate_summary_tables.py --results results/sweep_dgp1 \
    results/sweep_dgp1_nyt results/sweep_dgp1_seq results/sweep_dgp1_seq_nyt

# Example bounds + parallel-trends figures (notebook, ~2–3 min) -> figures/example_plots/
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/example_bounds.ipynb

# Calibration-curve figure (notebook, ~8 min) -> figures/calibration/
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/qg_calibration_curves.ipynb

# 7. Application (needs the HRS data, see applications/dobkin/data/README.md)
#    -> applications/dobkin/**/tables/, figures/dobkin/
for d in applications/dobkin applications/dobkin/never_hosp; do
  for n in catboost linear dummy; do
    uv run jupyter nbconvert --to notebook --execute --inplace $d/sensitivity_$n.ipynb
  done
done

# Comparison with Rambachan and Roth (2023), in R (~11 min, reads the bounds of the
# CatBoost notebook) -> applications/dobkin/never_hosp/tables/honestdid_*.csv,
# figures/dobkin/never_hosp/honestdid_eventstudy_{rm,sd}_dr.pdf
# Once: restore the locked R packages and register the R kernel in .venv.
(cd applications/dobkin/never_hosp/honestdid &&
  Rscript -e 'renv::restore(prompt = FALSE)' &&
  uv run Rscript -e 'IRkernel::installspec(sys_prefix = TRUE)')
uv run jupyter nbconvert --to notebook --execute --inplace \
    applications/dobkin/never_hosp/honestdid/honestdid_dr.ipynb

# LaTeX tables of the application -> tables/dobkin/ (from the committed results,
# no HRS data needed)
uv run python scripts/generate_application_tables.py
```

Useful variations:

```bash
# List the scenarios a config expands to, without running anything:
uv run python scripts/run_sweep.py --config simulations/config/sweep_dgp1.yaml --dry-run

# Override output directory or parallelism:
uv run python scripts/run_sweep.py --config <cfg> --out-dir <dir> --n-jobs 4
```

### Configs and the shared design

The production design lives in exactly one file,
[`simulations/config/design.yaml`](simulations/config/design.yaml): `mu2`,
`gamma`, `eps_scale`, `seed_master`, `level`, `aggregation`, `estimand`, the
`posited` scalars, the panel size, plus the `oracle` producer matrix and the
`tuning` protocol. Every sweep config declares `extends: design.yaml` and carries
only what is run-specific (`n_rep`, `n_jobs`, `output_dir`, its tuned-learner
cache, its own grid axes); the scripts and the notebooks read the same file, so
no design value is transcribed twice.

A resolved config has a `base` block of scalar defaults and a `grid` block of
lists expanded to the cartesian product of scenarios. Merging happens before the
run, so `metadata.yml` records the *resolved* config. All five configs are
documented inline:
[`smoke.yaml`](simulations/config/smoke.yaml),
[`sweep_dgp1.yaml`](simulations/config/sweep_dgp1.yaml),
[`sweep_dgp1_seq.yaml`](simulations/config/sweep_dgp1_seq.yaml),
[`sweep_dgp1_nyt.yaml`](simulations/config/sweep_dgp1_nyt.yaml),
[`sweep_dgp1_seq_nyt.yaml`](simulations/config/sweep_dgp1_seq_nyt.yaml).

### Population artifacts

The coverage harness draws no population sample. Per design cell
`(dgp_type, assignment_method, control_group)` it reads three committed tables
from `base.oracle_dir` — `oracle_params_{stem}.csv` (the calibration inputs),
`true_effects_{stem}.csv` (the coverage targets) and
`agg_weights_{stem}_{aggregation}.csv` — each checked against a `.meta.yml`
provenance sidecar recording the design it was produced under. A sidecar that
disagrees with the scenario raises; a missing one warns. The same check applies
to the tuned LightGBM caches via their `meta` block, so a cache tuned at one
`dgp_type`/`mu2`/`gamma`/`n_obs` cannot be applied silently to another.

The oracle *tables* are per assignment mechanism (`..._nt` vs `..._seq_nt`) —
the population sensitivity parameters genuinely differ, since the sequential
cohort propensity is a survival composition. The tuned *hyperparameters* are
not: one cache per (DGP, sample size) serves both mechanisms, so
`assignment_method` and `control_group` are recorded in the cache meta for
provenance but are not gating fields. `n_obs` *is* gating — the learners are
tuned at each size they will face.

The oracle tables are shared across sample-size rungs: they are population
constants estimated once on a large draw, so `n_obs` is deliberately absent
from their provenance check.

## Tuning the LightGBM learners

`scripts/tune_boosting.py` tunes the **per-rep nuisance learners** (the sweep's
`nuisance: nonlinear` arm), writing a committed, byte-reproducible JSON **per
sample-size rung**: full search →
`simulations/tuned/lgbm_dgp{N}_nonlinear_n{n_obs}.json`. The sweeps read these
through the `lgbm_params` path *template* in `design.yaml`, which each scenario
fills with its own `dgp_type`/`n_obs`; the script writes through the same
template, so producer and consumer cannot drift apart. A bare run covers every
`grid.n_obs` rung of the design.

```bash
uv run python scripts/tune_boosting.py
uv run python scripts/tune_boosting.py --n-obs 500   # one rung only
```

The oracle needs no learner at all (next section), so there is nothing else to tune.

The tuning protocol (panels, folds, trial counts, seed streams) and the panel
configuration come from `design.yaml`; the CLI flags override them. The learning
rate comes from there too and is fixed rather than searched, leaving
`n_estimators` to carry the shrinkage budget. Panels are
drawn at the design's `mu2`/`gamma`/`eps_scale`, and the learners are tuned on the
observed feature columns `X1`–`X4` — the ones the estimator sees. The cache's
`meta` block records the design so the consumer can refuse a mismatch.

## Oracle sensitivity parameters

The oracle sensitivity parameters (`cf_y`, per-estimand `cf_d` / `rho` / `mu2`) are
**closed forms in the DGP's own quantities** — nothing is fitted. The outcome side
follows from the factor structure of the latent loading, and the treatment side from
the long group probabilities `P(G | X, A)` together with their `A`-marginal. Both are
available for every `assignment_method` and `control_group`, so the parameters are
exact given the draw and carry only Monte Carlo error. The committed
tables are produced at `n = 500,000`.

One step (committed, so skippable on a fresh clone):

```bash
# Compute every population artifact at the design's oracle.n_obs (500,000), over
# the design's (dgp_type x assignment_method x control_group) matrix. ~10 min per
# stem, ~35–45 min for all four.
uv run python scripts/compute_oracle_params.py

# Just the true-effect and aggregation-weight tables, leaving oracle_params_* untouched.
uv run python scripts/compute_oracle_params.py --targets-only
```

The script is deterministic (fixed seed, and no RNG at all beyond the draw → byte-identical
reruns). For a quick trial without touching the committed outputs, reduce the sample size
and redirect the outputs:

```bash
uv run python scripts/compute_oracle_params.py --n-obs 100000 \
    --out-dir scratchpad/oracle
```

Note that `mu2` is a *reported* interpretability scale (the quasi-Gaussian inversion of
`cf_d`), never an input to the bound; it is also ~98% of the script's runtime.

## Figures and tables

[`docs/figures_index.md`](docs/figures_index.md) maps every paper figure and table
to the script that generates it and the output path. Committed outputs under
`figures/` and `tables/` are always regenerated from the current code and
committed results. Rendered LaTeX never lives under `results/`: the simulation
outputs there are inputs to the paper artifacts, not the artifacts themselves.

## Repository layout

| Path | Contents |
|---|---|
| `src/did_sensitivity/` | Package: `dgps/` (confounded staggered DGP), `sensitivity/` (calibration, closed-form oracle, cellwise/aggregated bounds), `simulation/` (coverage harness, runner, config resolution, population targets, IO), `visualization/` (bounds plots, robustness-value plots, coverage tables), `application/` (diagnostics and result tables of the application). |
| `simulations/config/` | `design.yaml` (the shared design; single source of truth) + the sweep configs that `extends:` it (`smoke.yaml`, `sweep_dgp1[_seq][_nyt].yaml`). |
| `scripts/` | CLI entry points: `run_sweep.py`, `compute_oracle_params.py`, `tune_boosting.py`, `generate_coverage_tables.py`, `generate_summary_tables.py`, `generate_application_tables.py`, and the local replication check `check_replication.py`. |
| `tests/` | pytest suite (minimal functional tests per module). |
| `docs/` | Paper-facing docs: the figures index. |
| `results/` | Simulation outputs (CSV + provenance sidecars) — gitignored except the committed `oracle/` (population artifacts) and `sweep_dgp1*/`. |
| `figures/` | Generated figures, PDF (committed; regenerable via the notebooks in steps 6 and 7). |
| `tables/` | Generated LaTeX tables, ready to `\input` (committed; regenerable via steps 4, 6 and 7). |
| `applications/dobkin/` | Empirical application: notebooks, tuned learners, data preparation, aggregate results, and the comparison with Rambachan and Roth (2023) in R (`never_hosp/honestdid/`). The HRS data are not included. |
| `notebooks/` | Paper-figure notebooks (outputs stripped by `nbstripout`): `example_bounds.ipynb` (application template: example bounds + parallel-trends diagnostic), `qg_calibration_curves.ipynb`. |

## Applying the method to real data

[`notebooks/example_bounds.ipynb`](notebooks/example_bounds.ipynb) doubles as
a template for real data: the "posited" arm runs unchanged on any panel
dataset — swap the simulated draw for your data, posit your own sensitivity
scalars, and keep the observable pre-trend segments of the parallel-trends
figure. The oracle arm, the counterfactual/confounding overlays, and the
true-effect overlays are simulation-specific and are dropped in an
application.

The paper's own application, [`applications/dobkin/`](applications/dobkin/), shows the
full workflow on the HRS data, with other learners, overlap and balance diagnostics, and
robustness values.

## Citation

```bibtex
@misc{bach2026sensitivityanalysistreatmenteffect,
      title={Sensitivity Analysis for Treatment Effect Varieties with Application to Difference-in-Differences},
      author={Philipp Bach and Victor Chernozhukov and Sven Klaassen and Jannis Kueck and Mara Mattes and Martin Spindler},
      year={2026},
      eprint={2612.31299},
      archivePrefix={arXiv},
      primaryClass={econ.EM},
      url={https://arxiv.org/abs/2612.31299},
}
```

## License

MIT — see [`LICENSE`](LICENSE).
