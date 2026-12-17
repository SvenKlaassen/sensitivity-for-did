# Figures index

Map from every figure and table of the paper to the code that generates it.
Coverage tables render from the committed sweep results
(`results/sweep_dgp1{,_nyt,_seq,_seq_nyt}/`), the application tables from the
committed aggregate results (`applications/dobkin/**/tables/`); everything is deterministic
(fixed seeds, no timestamps — reruns are byte-identical), except the R comparison of the
application (see [its README](../applications/dobkin/README.md)). Rendered assets live
under the top-level `figures/` (PDF) and `tables/` trees, never inside
`results/`.

## In the paper

| Paper asset | Source | Output |
|---|---|---|
| Quasi-Gaussian calibration curves (`fig:qg_calibration_example`) | [notebooks/qg_calibration_curves.ipynb](../notebooks/qg_calibration_curves.ipynb) | `figures/calibration/qg_calibration_curves.pdf` |
| Parallel-trends violation, never-treated controls (`fig:pt_violation_nt`, repeated as `fig:app:pt_violation_nt`) | [notebooks/example_bounds.ipynb](../notebooks/example_bounds.ipynb) | `figures/example_plots/parallel_trends_nt_att_<params>.pdf` |
| Cellwise ATT bounds for one panel (`fig:cellwise_bounds_example`) | [notebooks/example_bounds.ipynb](../notebooks/example_bounds.ipynb) | `figures/example_plots/cellwise_bounds_oracle_att_<params>.pdf` |
| Event-study ATT bounds for one panel (`fig:eventstudy_bounds_example`) | [notebooks/example_bounds.ipynb](../notebooks/example_bounds.ipynb) | `figures/example_plots/eventstudy_bounds_oracle_att_<params>.pdf` |
| Oracle sensitivity parameters, four designs (`tab:oracle_params_dgp1_{nt,nyt,seq_nt,seq_nyt}`) | [scripts/compute_oracle_params.py](../scripts/compute_oracle_params.py) | `results/oracle/oracle_params_dgp1_{nt,nyt,seq_nt,seq_nyt}.csv` + `tables/oracle/oracle_params_dgp1_{nt,nyt,seq_nt,seq_nyt}.tex` |
| Coverage across the four designs, panels by route (`tab:coverage_summary_n{500,5000}`) | [scripts/generate_summary_tables.py](../scripts/generate_summary_tables.py) | `tables/summary/coverage_summary_n{500,5000}.tex` |
| R² of the observed variables next to the confounding strengths, and of the cross-fitted learners, main design (`tab:covariate_r2_dgp1_nt`) | [scripts/generate_summary_tables.py](../scripts/generate_summary_tables.py) | `tables/summary/covariate_r2_dgp1_nt.tex` |
| Cellwise and event-study coverage, main design, least squares and logistic regression (`tab:{cellwise,aggregated}_coverage_dgp1_n5000_linear_nt_oracle_from_mu2`) | [scripts/generate_coverage_tables.py](../scripts/generate_coverage_tables.py) | `tables/sweep_dgp1/n5000/{cellwise,aggregated}_coverage_linear_oracle_from_mu2.tex` |
| Cellwise coverage, main design, gradient-boosted learners (`tab:cellwise_coverage_dgp1_n5000_nonlinear_nt_oracle_from_mu2`) | [scripts/generate_coverage_tables.py](../scripts/generate_coverage_tables.py) | `tables/sweep_dgp1/n5000/cellwise_coverage_nonlinear_oracle_from_mu2.tex` |

### Application

The notebooks need the HRS data (see
[applications/dobkin/data/README.md](../applications/dobkin/data/README.md)), the tables
only the committed aggregate results. All tables come from
[scripts/generate_application_tables.py](../scripts/generate_application_tables.py).

Second setting, the main specification (notebooks in
[applications/dobkin/never_hosp/](../applications/dobkin/never_hosp/), outputs in
`figures/dobkin/never_hosp/` and `tables/dobkin/never_hosp/`):

| Paper asset | Source | Output |
|---|---|---|
| Cellwise ATT bounds (`fig:rep_dobkin_cellwise`) | [sensitivity_catboost.ipynb](../applications/dobkin/never_hosp/sensitivity_catboost.ipynb) | `cellwise_bounds_catboost.pdf` |
| Event-study ATT bounds (`fig:rep_dobkin_aggregates`) | [sensitivity_catboost.ipynb](../applications/dobkin/never_hosp/sensitivity_catboost.ipynb) | `eventstudy_bounds_catboost.pdf` |
| Robustness values (`fig:rep_dobkin_rvs`, panels `fig:rep_dobkin_rv` and `fig:rep_dobkin_rva`) | [sensitivity_catboost.ipynb](../applications/dobkin/never_hosp/sensitivity_catboost.ipynb) | `robustness_values_{rv,rva}_catboost.pdf` |
| Overlap (`fig:dobkin_overlap`) | [sensitivity_catboost.ipynb](../applications/dobkin/never_hosp/sensitivity_catboost.ipynb) | `propensity_overlap_catboost.pdf` |
| Covariate balance (`fig:dobkin_balance`) | [sensitivity_catboost.ipynb](../applications/dobkin/never_hosp/sensitivity_catboost.ipynb) | `covariate_balance_catboost.pdf` |
| Event-study bounds by learner (`fig:dobkin_learners`) | [sensitivity_dummy.ipynb](../applications/dobkin/never_hosp/sensitivity_dummy.ipynb) | `comparison_eventstudy_bounds_all_models.pdf` |
| Predictive performance by learner (`tab:nuisance_dobkin`) | [generate_application_tables.py](../scripts/generate_application_tables.py) | `nuisance_comparison_dobkin.tex` |
| R² of the outcome change by event time (`tab:nuisance_r2_dy_eventtime_dobkin`) | [generate_application_tables.py](../scripts/generate_application_tables.py) | `nuisance_r2_dy_eventtime_dobkin.tex` |
| Cellwise and event-study estimates by learner (`tab:{cellwise,eventstudy}_estimates_dobkin`) | [generate_application_tables.py](../scripts/generate_application_tables.py) | `{cellwise,eventstudy}_estimates_dobkin.tex` |
| Comparison with Rambachan and Roth (2023), relative magnitudes (`fig:dobkin_honestdid_rm`) | [honestdid_dr.ipynb](../applications/dobkin/never_hosp/honestdid/honestdid_dr.ipynb) (R) | `honestdid_eventstudy_rm_dr.pdf` |
| Comparison with Rambachan and Roth (2023), smoothness (`fig:dobkin_honestdid_sd`) | [honestdid_dr.ipynb](../applications/dobkin/never_hosp/honestdid/honestdid_dr.ipynb) (R) | `honestdid_eventstudy_sd_dr.pdf` |

First setting (notebooks in [applications/dobkin/](../applications/dobkin/), outputs in
`figures/dobkin/` and `tables/dobkin/`):

| Paper asset | Source | Output |
|---|---|---|
| Cellwise and event-study ATT bounds (`fig:dobkin_first_cellwise`, `fig:dobkin_first_aggregates`) | [sensitivity_catboost.ipynb](../applications/dobkin/sensitivity_catboost.ipynb) | `{cellwise,eventstudy}_bounds_catboost.pdf` |
| Robustness values (`fig:dobkin_first_rvs`) | [sensitivity_catboost.ipynb](../applications/dobkin/sensitivity_catboost.ipynb) | `robustness_values_rv_catboost.pdf` |
| Predictive performance by learner (`tab:nuisance_dobkin_first`) | [generate_application_tables.py](../scripts/generate_application_tables.py) | `nuisance_comparison_dobkin.tex` |
| Cellwise and event-study estimates by learner (`tab:{cellwise,eventstudy}_estimates_dobkin_first`) | [generate_application_tables.py](../scripts/generate_application_tables.py) | `{cellwise,eventstudy}_estimates_dobkin.tex` |

## Generated alongside

The simulation appendix states that the replication package generates the
cellwise and aggregate tables for every design, sample size and set of learners.
These are:

| Asset | Source | Output |
|---|---|---|
| Cellwise, event-study and group coverage tables (`tab:{cellwise,aggregated,aggregated_group}_coverage_dgp1_n{500,5000}_{linear,nonlinear}_{nt,nyt,seq_nt,seq_nyt}_oracle_{from_mu2,from_r_mu2}`) | [scripts/generate_coverage_tables.py](../scripts/generate_coverage_tables.py) | `tables/sweep_dgp1{,_nyt,_seq,_seq_nyt}/n{500,5000}/{cellwise,aggregated,aggregated_group}_coverage_{linear,nonlinear}_oracle_{from_mu2,from_r_mu2}.tex` |
| R² of the observed variables, sequential assignment with never-treated controls (`tab:covariate_r2_dgp1_seq_nt`) | [scripts/generate_summary_tables.py](../scripts/generate_summary_tables.py) | `tables/summary/covariate_r2_dgp1_seq_nt.tex` |
| Example bounds for every estimand and both sensitivity-input arms | [notebooks/example_bounds.ipynb](../notebooks/example_bounds.ipynb) | `figures/example_plots/{cellwise,eventstudy}_bounds_{oracle,posited}_{ate,att,atu}_<params>.pdf` |

`<params>` encodes the DGP hyperparameters, currently
`dgp1_mu2-0.15_gamma-3.8_eps-5.0` (the main text's linear design; set
`nuisance = "nonlinear"` and point cell 2 at another sweep config to render a
variant, which lands under its own `<params>` stem).

The sweeps run the oracle sensitivity-input arm only, at two sample-size rungs
(`grid.n_obs: [500, 5000]` in `simulations/config/design.yaml`), rendered one
per `n{n_obs}/` subdirectory — the file stems carry the scenario axes only, so
the rungs would otherwise collide. The main text uses `n5000/`; `--n-obs`
renders a single rung. The single-example figures (`example_bounds.ipynb`) are
drawn at the largest rung only, so their stems carry no `n` token. The
`posited` arm appears only in the single-example figures, as the template for
real data.

The `r2_alpha_source` route suffix (`from_mu2` = quasi-Gaussian map re-evaluated
on the fitted `m_hat`; `from_r_mu2` = exact oracle `R2_alpha` passed through)
is read off the coverage CSVs. The main text uses `from_mu2`; the coverage
summary reports `from_mu2` in Panel A and `from_r_mu2` in Panel B.

Regenerate:

```
uv run python scripts/generate_coverage_tables.py --results results/sweep_dgp1
                                             # coverage tables, every rung (fast);
                                             # repeat for each sweep_dgp1* directory
uv run python scripts/generate_summary_tables.py --results results/sweep_dgp1 \
    results/sweep_dgp1_nyt results/sweep_dgp1_seq results/sweep_dgp1_seq_nyt
                                             # cross-design summary tables
uv run python scripts/generate_application_tables.py
                                             # application tables
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/<name>.ipynb
                                             # example_bounds.ipynb (~2 min), qg_calibration_curves.ipynb
```
