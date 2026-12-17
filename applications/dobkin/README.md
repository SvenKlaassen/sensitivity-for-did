# Application: hospitalizations and out-of-pocket medical spending

Code for the empirical application of the paper (Section `sec:app_dobkin` and the
application appendix), which revisits Dobkin et al. (2018) with data from the Health and
Retirement Study (HRS) in two settings. The code and the aggregate results are in this
repository, **the person-level HRS data are not**. [`data/README.md`](data/README.md)
explains how to obtain and create the two datasets.

| | First setting | Second setting (main specification) |
|---|---|---|
| Folder | this folder | [`never_hosp/`](never_hosp/) |
| Data | `data/HRS_long.csv` | `data/HRS_long_never_hosp.csv` |
| Persons | 656, hospitalized in waves 8–11 | the same 656 and 1,982 never hospitalized |
| Controls | Persons hospitalized later. The wave-11 cohort serves as never-treated | Persons hospitalized later or never |
| Cells | 9 | 16 |

## Run order

Create the data first. Then run the notebooks from the repository root, the first
setting before the second, and the constant learner last in each setting, because it
reads the results of the other two to compute the implied robustness values:

```bash
for d in applications/dobkin applications/dobkin/never_hosp; do
  for n in catboost linear dummy; do
    uv run jupyter nbconvert --to notebook --execute --inplace $d/sensitivity_$n.ipynb
  done
done
uv run python scripts/generate_application_tables.py
```

| Notebook (in both folders) | Content |
|---|---|
| `tuning_catboost.ipynb` | Tunes CatBoost for the outcome regression and the propensity score. Writes `tuned/catboost_dobkin.json`, which is committed, so this step can be skipped |
| `sensitivity_catboost.ipynb` | Main learner: estimates, bounds, robustness values, overlap, covariate balance, predictive performance |
| `sensitivity_linear.ipynb` | The same with linear and logistic regression |
| `sensitivity_dummy.ipynb` | The same with a constant learner (no covariates), and the implied robustness values of the covariates. In the second setting also the figure that compares the learners |

The six sensitivity notebooks take about 5 minutes in total. The last command needs no
HRS data.

The executed notebooks show only aggregate results. Their outputs are stripped before a
commit.

## Outputs

| Path | Content |
|---|---|
| `tables/`, `never_hosp/tables/` | Aggregate results as CSV and JSON |
| [`tables/dobkin/`](../../tables/dobkin/) | LaTeX tables of the paper, second setting in `never_hosp/` |
| [`figures/dobkin/`](../../figures/dobkin/) | Figures of the paper as PDF, second setting in `never_hosp/` |

In the result folders:

- `estimates_*`: estimates, standard errors, `RV_mu` and `RVa_mu`, by cell and event time.
- `bounds_*`: identified sets and confidence intervals at the posited inputs.
- `implied_values_*`: implied robustness values of the covariates.
- `nuisance_*`: cross-fitted performance of the learners.
- `common_support_*`: units of each cell outside the common support of the propensity score.

Only the figures that the paper uses are saved. The notebooks show the others when they
run. [`docs/figures_index.md`](../../docs/figures_index.md) maps each figure and table of
the paper to its source.
