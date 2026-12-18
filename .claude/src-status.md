# src map

What each module in `src/did_sensitivity/` owns. Everything listed is implemented and
tested; add a row when a module lands. The details behind each row — contracts, traps,
and the reasons behind specific constants — live in the module and function docstrings,
which are the source of truth; this table is only an index.

| Module | Public API | Owns |
|---|---|---|
| `dgps/dgp_confounded_did.py` | `make_confounded_did_data`, `counterfactual_ite`, `long_group_probabilities`, `loading_basis`, `loading_amplitudes`, `expected_loading_amplitude`, `DEFAULT_X_COLS` | The panel generator: bounded sin+cos latent-factor loading, quasi-Gaussian long propensity, simultaneous or sequential cohort assignment. `loading_basis` + `loading_amplitudes` are the single definition of the loading, so in-family changes need no oracle edit. |
| `sensitivity/weights.py` | `weights_ate`, `weights_att`, `weights_atu`, `weights_gate` | Per-estimand weight pairs `(ell1, ell0)`. ATT/ATU take the treated share `p1` explicitly. |
| `sensitivity/calibration.py` | `long_propensity`, `ipw_representer`, `estimand_representer`, `conditional_second_moment`, `representer_second_moment`, `r2_alpha`, `short_representer_signal`, `long_representer_signal` | Quasi-Gaussian `mu2 -> R2_alpha` for any representer, and the orthogonal representer-moment signals the treatment side is built from. Closed-form Bernoulli mixture plus Gauss-Hermite over `A`. The limits of the long propensity are the argument `long_clip`, default [0.01, 0.99]; the application sets [0, 0.99]. |
| `sensitivity/utils.py` | `cell_membership`, `one_minus_r2_curve`, `mckelvey_zavoina_r2`, `latent_index_r2` | Leaf helpers: the single definition of a cell's treated/control masks, the `1 - R2_alpha(mu2)` curve, the R² of the latent treatment index, and the shared deterministic LightGBM kwargs. |
| `sensitivity/oracle.py` | `cs_cell_grid`, `oracle_sensitivity_parameters` | Closed-form population sensitivity parameters per cell and estimand, and the R² without and with the confounder per cell. Nothing is fitted and no RNG is consumed. |
| `sensitivity/cellwise.py` | `cellwise_bounds`, `fit_cellwise`, `fit_cellwise_from_fit`, `CellwiseResult`, `estimand_cell`, `normalize_sensitivity` | Per-cell short target and OVB bounds with influence-function endpoint CIs. One `DoubleMLDIDMulti` fit serves every estimand as nuisance provider only. `estimand_cell` is the per-cell body, usable with any cross-fitted predictions. `fit_cellwise_from_fit` takes a fitted `DoubleMLDIDMulti` with custom learners. |
| `sensitivity/aggregation.py` | `aggregated_bounds` | Stacked event-study / group / time aggregation of the cellwise objects, reading doubleml's weights only and reusing one fit. |
| `sensitivity/robustness.py` | `robustness_value_cell`, `robustness_values`, `aggregated_robustness_values` | `RV_mu`/`RVa_mu` (paper `sec:app_dobkin`): the smallest `mu2 = R2_y = x` at which the bound or its one-sided CI reaches the null value `H0`. Root search on the existing bound functions, capped at `WEAK_OVERLAP_THRESHOLD`. With `H0` set to the estimates with covariates and `floor_positive_delta=False`, it gives the equivalent confounding strength of the covariates (`subsec:appdx_dobkin_learners`). |
| `application/` | `catboost_role_kwargs`, `extract_cell_diagnostics`, `common_support`, `plot_propensity_overlap`, `plot_covariate_balance`, `nuisance_performance_table`, `mz_r2_without_covariate`, `cellwise_estimates_table`, `eventstudy_estimates_table`, … | Helpers of the empirical application: deterministic CatBoost settings, overlap and balance diagnostics, predictive performance of the learners, LaTeX tables. |
| `simulation/coverage.py` | `run_simulation`, `simulate_coverage`, `expand_scenarios` | The coverage harness: reads the committed population artifacts, runs the repetition loop, reduces to one-sided coverage and to the mean R² of the cross-fitted nuisances. The determinism contract lives here. |
| `simulation/config.py` | `load_config`, `oracle_stem`, `posited_to_scalars`, `GRID_KEY_ORDER` | YAML resolution (`extends:` chains, canonical grid order) and the artifact stem convention. |
| `simulation/population.py` | `true_cell_effects`, `aggregation_structure` | Population targets and aggregation weights from one large draw, on the same cell populations the estimator fits. |
| `simulation/io.py` | `save_results` | CSV writer with a fixed line terminator plus `metadata.yml`; the run timestamp never enters the determinism-checked CSVs. |
| `visualization/bounds.py` | `plot_eventstudy_bounds`, `plot_cellwise_bounds`, `overlay_true_effects` | Bounds plots from estimation output alone — no `dgps`/`oracle`/`simulation` imports, so they run on real data. |
| `visualization/robustness.py` | `plot_robustness_values` | Robustness values by event time, one line per cohort plus the event-study aggregate. |
| `visualization/tables.py` | `cellwise_coverage_table`, `aggregated_coverage_table`, `coverage_summary`, `coverage_summary_table`, `covariate_r2_table` | booktabs `.tex` tables per `(nuisance, sensitivity_input)` slice, rows in fixed ATE/ATT/ATU order, the cross-design summary at the binding endpoint, and the R² of the observed variables. Simulation-only. |
| `visualization/_style.py` | `save_figure`, `style_context` | Shared rc context and palette; `save_figure` writes PDF only and strips its `CreationDate` so reruns are byte-identical. |

## Tests

One or two functional tests per module, exercising the main path end to end — the testing
policy in CLAUDE.md. `tests/test_{qg_curves,dgp_confounded_did,oracle,cellwise,aggregation,
robustness,nuisance_performance,coverage,run_simulation,config,visualization}.py` mirror the modules above. Two of them
guard cross-cutting contracts worth knowing about: `test_cellwise.py` pins
`cell_membership` against doubleml's own per-cell subsetting (the tripwire if a doubleml
upgrade changes its rule), and `test_run_simulation.py` checks that `n_jobs=2` reproduces
`n_jobs=1` exactly.

## Generated outputs

- `notebooks/qg_calibration_curves.ipynb` → `figures/calibration/`
- `notebooks/example_bounds.ipynb` → `figures/example_plots/`; doubles as the
  copy-paste application template, since its posited path runs unchanged on real data
- `scripts/generate_coverage_tables.py` → `tables/<sweep>/n{n_obs}/`
- `scripts/generate_summary_tables.py` → `tables/summary/`
- `applications/dobkin/{,never_hosp/}sensitivity_*.ipynb` (HRS data, not in the repository) →
  `applications/dobkin/{,never_hosp/}tables/` (aggregate CSV/JSON) + `figures/dobkin/`
- `scripts/generate_application_tables.py` → `tables/dobkin/`
- `scripts/compute_oracle_params.py` → `results/oracle/*.csv` + `tables/oracle/*.tex`

Rendered LaTeX never goes under `results/`. All registered in
[docs/figures_index.md](../docs/figures_index.md).

## Cross-references

Math and notation: [notation.md](rules/notation.md).
Reading coverage output: [coverage-evaluation.md](coverage-evaluation.md).
