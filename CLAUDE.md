# sensitivity-for-did

## Project
Simulation package for sensitivity analysis in staggered-adoption difference-in-differences (DiD) under unobserved confounding. Replication package for the paper *Sensitivity Analysis for Treatment Effect Varieties with Application to Difference-in-Differences* (in preparation). Targets AEA Data and Code Availability Policy replication standards. This repository is public.

## Stack invariants
- Python 3.13 only (pinned via `.python-version`).
- `uv` for environment + lockfile management; commit `uv.lock`.
- `ruff` for format + lint; settings in `pyproject.toml`.
- `pytest` for tests. **Testing policy: keep suites minimal** — one or two functional tests per module that exercise the main path end-to-end; no exhaustive per-helper tests.
- YAML for simulation configs.
- R only in `applications/dobkin/never_hosp/honestdid/` (comparison with Rambachan and Roth), pinned with `renv`; commit `renv.lock`.
- `pre-commit` enforces format + lint on every commit, and strips notebook outputs (`nbstripout`).

## Layout map
- `src/` — `did_sensitivity` package (src layout).
- `simulations/` — YAML configs + sweep definitions, tuned LightGBM caches.
- `scripts/` — CLI entry points (run a sim, build figures/tables, `check_replication.py`).
- `notebooks/` — paper-figure notebooks (outputs stripped).
- `tests/` — pytest suite.
- `results/` — simulation outputs, CSV only (gitignored, except the tracked `oracle/` and `sweep_dgp1*/` outputs).
- `figures/` — generated plots, PDF only (committed; regenerate via the notebooks in `notebooks/` and `applications/dobkin/`).
- `tables/` — generated LaTeX tables, ready to `\input` (committed; `oracle/` from `scripts/compute_oracle_params.py`, `sweep_*/n{n_obs}/` from `scripts/generate_coverage_tables.py`, `summary/` from `scripts/generate_summary_tables.py`, `dobkin/` from `scripts/generate_application_tables.py`). Rendered LaTeX never goes under `results/`.
- `applications/dobkin/` — empirical application on HRS data: first setting at the top level, second (main) setting in `never_hosp/`, with the R comparison in `never_hosp/honestdid/`; aggregate results in `tables/` (committed), data in `data/` (never committed, only its README).
- `docs/` — paper-facing docs incl. `figures_index.md`.

## Paper cross-check
The paper is the source of truth for the math and notation. Anything implemented or ported — formulas, estimands, representers, calibration, DGP, defaults — must be cross-checked against it before it is considered done. Cite the relevant equation/table label (e.g. eq. `ralpha_mu`, Table `tab:lookup_binary`) in code docstrings or the commit message, and flag any place the code intentionally deviates. Notation: [.claude/rules/notation.md](.claude/rules/notation.md) (loads for `src/**`).

## Interaction
- A question is not a request for action. Answer it and do not edit.
- While the user questions a past change, answer and wait for direction before editing anything.
- Do not end replies with questions or suggestions for next steps, because a later message could be misread as an answer to them.

## Determinism contract
`seed_master` flows YAML → `run_simulation` → all RNGs. Reruns of the smoke study (`uv run python scripts/run_sweep.py --config simulations/config/smoke.yaml`) must produce byte-identical CSVs. Any non-determinism is a bug. `uv run python scripts/check_replication.py` checks this, runs the tests, and re-renders every LaTeX table from the committed results against the committed `tables/`.

## Don't-do list
- Don't commit anything that is not part of the replication package (check `git status` before staging).
- Don't commit anything under `results/` beyond the tracked `oracle/` and `sweep_dgp1*/` outputs; don't commit figures or tables you haven't regenerated from the current code/results.
- Don't commit HRS data. `applications/dobkin/data/*.csv` and `applications/dobkin/replication/` are person-level data under conditions of use and gitignored. No person-level rows or `hhidpn` values in any tracked file, notebook output or log.
- Don't commit notebooks with outputs.
- Don't `--amend` published commits.
- Don't skip pre-commit hooks (`--no-verify`).
- Don't run the full production sweeps (`run_sweep.py --config simulations/config/sweep_dgp1*.yaml`) without explicit user request — they take hours.

## Pointers
- [.claude/src-status.md](.claude/src-status.md) — what each `src/` module owns (keep updated as modules land).
- [.claude/coverage-evaluation.md](.claude/coverage-evaluation.md) — how to read `results/*/cellwise_coverage.csv` (binding side only); tool: `.claude/tools/binding_coverage.py`.
- [.claude/rules/notation.md](.claude/rules/notation.md) — math symbols + term glossary.
- [docs/figures_index.md](docs/figures_index.md) — paper ↔ script map.
