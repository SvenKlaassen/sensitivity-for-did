# Evaluating cellwise coverage: the binding side

How to read `results/*/cellwise_coverage.csv`. Agent-facing protocol; the tool that
implements it is [tools/binding_coverage.py](tools/binding_coverage.py), which is
deliberately **not** in `src/` or `scripts/` — the replication artifact stays limited to
what reproduces the paper.

```
uv run python .claude/tools/binding_coverage.py            # all sweeps
uv run python .claude/tools/binding_coverage.py --dgp 1    # one DGP
uv run python .claude/tools/binding_coverage.py --check    # premise checks, exit 1 on fail
uv run python .claude/tools/binding_coverage.py --out results/evaluation   # + CSVs
uv run python .claude/tools/binding_coverage.py --aggregated --dgp 1       # aggregates
```

## Why only one side counts

The sweep records four one-sided coverages per cell: `sensitivity_{lower,upper}_coverage`
and `standard_{lower,upper}_coverage`. Under the `oracle` calibration arm the bias identity
holds with equality, so **the true effect lies on one endpoint of the identified set**. That
endpoint is *binding* — it targets the nominal level with zero slack — and the opposite one
is conservative by construction (its coverage is ~1 whatever the estimator does). Averaging
the two, or quoting the conservative one, measures nothing.

So: evaluate the binding side, and treat the other side as a premise to be checked, not a
result to be reported.

**Binding-side rule.** `theta_s_bias > 0` (the short estimate overshoots, so the truth lies
below) ⇒ the **lower** endpoint binds. `theta_s_bias < 0` ⇒ the **upper** endpoint binds.

Two independent confirmations, both automated in `--check`:

- The *tight endpoint* rule — the endpoint whose cross-rep bias is closer to zero, i.e. the
  one the truth actually sits on (`|sensitivity_lb_bias|` vs `|sensitivity_ub_bias|`) — picks
  the same side. `rule_concordance` must stay at **1.0**; anything less means the bias
  identity no longer pins the truth to an endpoint and the whole split needs re-deriving.
- The selected side is the lower of the two sensitivity coverages in ≥99% of rows, and the
  non-binding side's minimum stays at or above the nominal level.

This matches the paper's own reading ([paper/part3-montecarlo.tex](../paper/part3-montecarlo.tex)):
only the endpoint on the side of the cell bias is binding, so a cell with `theta_s_bias < 0`
resolves to the upper endpoint.

**Ambiguous cells.** Where `|theta_s_bias| < 2 · theta_s_std / sqrt(n_rep)` the bias sign is
within Monte-Carlo noise and the side is not resolved. Flagged as `binding_ambiguous`, kept
in the tables, reported as a share by `--check` (expect a few percent). Discount a minimum
that comes from an ambiguous cell.

## Report structure

Never report the pooled average alone — it hides everything. `dgp_type` and `n_obs` dominate
the variation, so the report is **blocked by `(dgp_type, n_obs)`** and every table is computed
within a rung. Inside each block:

1. **Headline** — `n_cells`, `mean`, `sd`, `min`, `q05`/`q10`/`median`/`q90`, `frac_below`,
   `frac_at_nominal`, `std_mean`, `ratio_median`. Level *and* spread: a block at mean 0.86
   with sd 0.02 and one at mean 0.86 with sd 0.36 are entirely different findings.
2. **Breakdowns** — the same statistics one-way over `assignment_method`, `control_group`,
   `nuisance`, and `calibration` (the `sensitivity_input`/`r2_alpha_source` pair). Axes the
   block holds constant are named rather than tabulated.
3. **Weakest cells** — the worst *K*, fully identified, with `theta_s_bias`,
   `sens_half_width`, `bias_over_half_width` and the binding standard coverage.
4. **Pattern scan** — `event_time` (`t_eval − g`), cohort `g`, `phase` (pre/post), `estimand`.
   This is what separates "a pattern" from "one broken corner".
5. **Sanity checks** — the premises above, plus scenario balance.

### Statistics, and what each is for

| column | meaning |
|---|---|
| `mean`, `median` | level of the binding side against nominal |
| `sd`, `q05`, `q10`, `q90` | spread — the point of the exercise, since per-cell coverage is a high-variance statistic here |
| `min` | the weakest cell in the group |
| `frac_below` | share of cells significantly under nominal: below `level − 1.96·sqrt(level(1−level)/n_rep)`. At `level=0.90`, `n_rep=500` the MC se is 0.0134 and the threshold 0.874 — derive it, never hard-code |
| `frac_at_nominal` | share at or above nominal |
| `std_mean` | the standard interval on the **same** side — the value-added baseline. A binding sensitivity mean of 0.83 against a standard mean of 0.23 is the headline result, not a failure |
| `ratio_median` | median `bias_over_half_width` — see below |

### `bias_over_half_width` is the interpretive key

It separates the two failure modes, and a low binding coverage means nothing until you look
at it:

- **≈ 1** — the band is on target and the truth sits on the endpoint as designed. Low coverage
  here is Monte-Carlo dispersion of a *zero-slack* endpoint, not a defect. With half-width
  ≈ 1.3 and endpoint sd ≈ 0.35, a ±30% per-cell error in the estimated band moves coverage
  anywhere across `[0.57, 0.99]`, while the Monte-Carlo error on a coverage estimate at
  `n_rep=500` is only 0.013 — so a wide per-cell spread is real dispersion of that ratio, not
  noise, and single cells must not be read as pass/fail.
- **≫ 1** — the truth is outside the identified set. The band was never meant to cover this;
  it is bias outside its mandate, in practice a misspecified nuisance.

The coverage *guarantee* lives in the `posited` arm (conservative `rho = 1`), which no
committed sweep currently runs. Do not read the oracle arm as if it were that guarantee.

## Design-axis facts the tool encodes

- `assignment_method` and `control_group` vary **only across sweep directories**
  (`sweep_dgp1[_seq][_nyt]`), so directories must be pooled to split on them.
- `sensitivity_input` is `oracle` in every committed sweep; the calibration axis that
  actually varies is `r2_alpha_source` (`from_mu2` / `from_r_mu2`). Both are folded into one
  `calibration` column so a future `posited` run slots in unchanged.
- Scenario columns are written only for keys the config swept in its `grid` block; base-level
  values are backfilled from each directory's `metadata.yml` (this is why `results/smoke/`,
  which has no `nuisance` column, still loads).
- The tool's default is every `results/sweep_*` directory, which pools whatever untracked
  exploratory runs happen to be in the working tree. It prints the directories it read on the
  first line — check it, or pass `--results` explicitly to restrict to the committed sweeps.
- Every `(g, t_pre, t_eval)` cell uses the **universal** baseline: `t_pre` is fixed at the last
  pre-treatment period `g-1` for both pre- and post-treatment `t_eval` (`cs_cell_grid` in
  `src/did_sensitivity/sensitivity/oracle.py`, matching doubleml's
  `gt_combinations="universal"` in `_fit_did_multi`). So `phase="pre"` cells for a cohort all
  share one `t_pre`, and `delta_t = t_eval - t_pre` grows with pre-treatment horizon instead of
  staying at 1 — read `event_time`/`delta_t` patterns with that in mind.

## Aggregated coverage (`--aggregated`)

`--aggregated` applies the same binding-side rule to `results/*/aggregated_coverage.csv`,
whose units are `scheme` x `aggregation` (event times for `eventstudy`, cohorts for `group`).
Frames written before the `scheme` column existed load as `eventstudy`.

One caveat is specific to aggregates. When the cellwise biases of an aggregate have mixed
signs and nearly cancel, `|B_agg|` is within a few standard errors of zero, so its sign is
unreliable. The endpoint CIs then use the sign-free variance, which is conservative on both
sides. The CSV records how often this happened (`sign_free_share`). Rows with
`sign_free_share >= 0.5` are **near cancellation**: the truth is not pinned to one endpoint,
so the binding-side premise does not apply. The report lists them in their own block, and
`--check` leaves them out of the premise checks (`near_cancellation_rows` counts them).
Over-coverage there is expected and is not a failure.

## Snapshot (2026-08-24, commit `add4fe9`)

Pooled over the four committed sweeps (`sweep_dgp1{,_nyt,_seq,_seq_nyt}`, `n_rep=500`,
nominal 0.90, universal baseline). Recorded so a later run can be compared, not as a target.
All premise checks pass (concordance 1.000, binding-is-lower 1.000, conservative min 0.910,
ambiguous share 0.005).

| block | binding mean | sd | min | std_mean |
|---|---|---|---|---|
| DGP1, n=500 | 0.901 | 0.038 | 0.756 | 0.525 |
| DGP1, n=5000 | 0.895 | 0.035 | 0.764 | 0.106 |

Patterns worth knowing before re-deriving them:

- The `nonlinear` arm carries the weak cells in both rungs (mean 0.895 / 0.892 against 0.907 /
  0.898 linear, and ~30% of its cells below nominal against 2-6%). This is the post-retune
  state; the earlier collapse to a 0.42 minimum, from a first tuning of the nuisance
  learners that degraded bound coverage, is gone.
- Degradation with `n` is the signature of the zero-slack design: bias is fixed while the
  endpoint sd shrinks, so a band that is off by a fixed fraction converges to 0 or 1 coverage.
  A block getting *worse* at n=5000 is expected, not a regression.
- `calibration` is no longer neutral: `from_mu2` runs below `from_r_mu2` in both rungs, most
  visibly at n=5000 (0.886 against 0.904, with 23% of cells below nominal against 13%), and
  the weakest cells are almost all `from_mu2` under a nonlinear nuisance. Route differences
  are now an aggregate story, not only a per-cell one.
- Pre-treatment horizons remain the weak side, but read `event_time`/`delta_t` under the
  universal baseline (see the design-axis note above) before comparing across runs.

## Caveat on the paper prose

[paper/part3-montecarlo.tex](../paper/part3-montecarlo.tex) no longer quotes
coverage numbers inline -- it `\input`s the generated tables, so a rerun plus
`scripts/generate_coverage_tables.py` keeps it current. Its *copies* of those tables under
`paper/tables/` are a separate mirror and do go stale; check them against the
top-level `tables/` tree after any rerun. If prose numbers reappear, re-derive them with this
tool rather than hand-reading a table.
