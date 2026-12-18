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
reads the results of the other two to compute the equivalent confounding strength of
the covariates:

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
| `sensitivity_dummy.ipynb` | The same with a constant learner (no covariates), and the equivalent confounding strength of the covariates. In the second setting also the figure that compares the learners |

The six sensitivity notebooks take about 5 minutes in total. The last command needs no
HRS data.

### Comparison with Rambachan and Roth (2023)

[`never_hosp/honestdid/honestdid_dr.ipynb`](never_hosp/honestdid/honestdid_dr.ipynb)
computes the robust confidence sets of Rambachan and Roth (2023) for the event study of
the second setting. It uses R: doubly robust estimates from the package `did` and
confidence sets from `HonestDiD`, under restrictions on relative magnitudes and on
smoothness.

It needs R 4.6. The R packages are locked in `never_hosp/honestdid/renv.lock`. Run it
after `never_hosp/sensitivity_catboost.ipynb`, whose bounds set the y-axis range of the
figures:

```bash
# once: restore the R packages and register the R kernel in the project's .venv
cd applications/dobkin/never_hosp/honestdid
Rscript -e 'renv::restore(prompt = FALSE)'
uv run Rscript -e 'IRkernel::installspec(sys_prefix = TRUE)'
cd -

uv run jupyter nbconvert --to notebook --execute --inplace \
    applications/dobkin/never_hosp/honestdid/honestdid_dr.ipynb
```

It takes about 11 minutes. Two warnings are expected, and the notebook explains them:
"CI is open at one of the endpoints" and "Solution may be inaccurate".

Reruns are not byte-identical: the estimates can differ in the last digits (about the
13th) between R sessions, and the solver turns this into differences of up to 0.3 dollars
in the smoothness confidence sets for `M = 0`. No number in the paper changes.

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
- `implied_values_*`: equivalent confounding strength of the covariates.
- `nuisance_*`: cross-fitted performance of the learners.
- `common_support_*`: units of each cell outside the common support of the propensity score.
- `honestdid_*` (second setting only): doubly robust estimates by cell and event time,
  confidence sets of Rambachan and Roth (2023) on the default grids (`rm`: relative
  magnitudes, `sd`: smoothness) and at the values in the figures (`eventstudy_rm`,
  `eventstudy_sd`), and the smallest grid values at which the sets contain zero
  (`breakdown`).

Only the figures that the paper uses are saved. The notebooks show the others when they
run. [`docs/figures_index.md`](../../docs/figures_index.md) maps each figure and table of
the paper to its source.
