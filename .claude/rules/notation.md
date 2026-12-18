---
paths:
  - "src/**"
---

# Notation

Math symbols used in the paper and the package, mirroring the canonical paper notation (Chernozhukov, Cinelli, Newey, Sharma, Syrgkanis — *Long Story Short* / LSS). Use the same names in code where possible.

The paper is the source of truth for the math. Check this file before introducing a symbol or a defined term in the paper or the code, and update it in the same change.

## Where the paper defines symbols and terms

"Defined in" names the label of the section or display where the symbol or term is first defined. It stays empty until it has been checked in the text. Clashes are raised, not silently renamed.

| Symbol or term | LaTeX | Meaning | Defined in |
|---|---|---|---|
| `ΔL_{ik}`, loading gap | `\Del L_{ik}` | `L_{i,t₁} − L_{i,t₀}` for cell `k` | part2, running-example paragraph after the long and short models |
| `e`, event-time horizon | `e` | `t₁ − g` of the cells in an event-study profile; `e < 0` for pre-treatment cells | part2 `subsec:agg-effects` |
| `t₀`, `t₁`, base and evaluation period | `t_0`, `t_1` | the two periods of the pre--post difference `ΔY_k = Y_{t₁} − Y_{t₀}` of cell `k` | part2 `sec:did`, cell-set display in the staggered-adoption setup |
| post-treatment cell, pre-treatment cell | | `t₀ < g ≤ t₁`, and `max(t₀, t₁) < g` with `t₀ ≠ t₁` | part2 `sec:did`, sentences after the cell-set display |
| universal base period | | `t₀ = g − 1` for every cell of cohort `g` (the other option is `t₀ = t₁ − 1`) | part2 `sec:did`, sentences after the cell-set display |
| `q̲`, clipping level | `\underline q` | long propensity clipped to `[q̲, 1 − q̲]` in the calibration map (simulation: 0.01); not `c`, which is taken | appendix-montecarlo `subsec:app:implementation` |
| `r_{q̲}(μ²)` | `r_{\underline q}(\mu^2)` | calibration map with the long propensity clipped to `[q̲, 1 − q̲]` before the average over `A`; the oracle `μ²_k` inverts this map (`subsec:app:oracle` writes `r(μ²_k)` and points here) | appendix-montecarlo `subsec:app:implementation` |
| `p̃^short_{cell,i,g}`, `h̃^short_{i,g}` (simulation) | `\tilde p^{\mathrm{short}}_{\mathrm{cell},i,\g}`, `\tilde h^{\mathrm{short}}_{i,\g}` | covariate cell propensity and covariate adoption probability that the QG calibration transforms; the average of the long version over `A ∼ N(0,1)`, not the short propensity `p_k(X)` of the cell (the tilde marks this; `\tilde p(X)` in the App B.2 proof is an unrelated mean-value point) | appendix-montecarlo `subsec:app:assignment` |
| `χ_{i,g}`, `β_g`, `clip_{[a,b]}` (simulation) | `\chi_{i,\g}`, `\beta_{\g}`, `\operatorname{clip}_{[a,b]}` | clipped logit index and coefficient vector of cohort `g` in the covariate assignment model; `clip_{[a,b]}(x) = min{max{x, a}, b}` (`β_g` indexed by the cohort, not by `j`, which is the cohort position `j_i`) | appendix-montecarlo `subsec:app:assignment`, Covariate Assignment Probabilities |
| `φ_t`, `φ̄_k` (simulation) | `\varphi_t`, `\bar\varphi_k` | phase `2πu_t + φ₀` of the loading cycle in period `t` (so `φ₀` is the phase at `t = 0`), and the phase `(φ_{t₀} + φ_{t₁})/2` at the midpoint of the two periods of cell `k` (the unit amplitude and phase `ā_i`, `φ_i` were removed; the loading has one form, linear in `a_i`, `c_i`) | appendix-montecarlo `eq:dgp_cell_confounder` |
| `η²_{ΔY_k~D_kX}`, `η²_{ΔY_k~D_kXA_k}` | `\eta^2_{\Del Y_k\sim D_kX}`, `\eta^2_{\Del Y_k\sim D_kXA_k}` | nonparametric R² of the observed variables, and of the observed variables and `A_k`, for `ΔY_k` in the cell population (`D_k` is part of the baseline, as in LSS); `R²_{Y−g_s~g−g_s,k}` is the partial R² between them | appendix-montecarlo `subsec:app:covariate_r2` |
| `D*_k`, `v_k`, `η²_{D*_k~X}`, `η²_{D*_k~XA_k}` | `D_k^\ast`, `v_k`, `\eta^2_{D_k^\ast\sim X}`, `\eta^2_{D_k^\ast\sim XA_k}` | latent index of the QG calibration in cell `k` (short propensity `p_k(X)`, strength `μ²_k`), `v_k = Var(Φ⁻¹(p_k(X)))`, and the shares `v_k/(1+v_k)` (McKelvey--Zavoina R²) and `(v_k+μ²_k)/(1+v_k)`; `μ²_k` is the partial R² between them | appendix-montecarlo `subsec:app:covariate_r2` |
| `η²_{D*~X}` | `\eta^2_{D^\ast\sim X}` | McKelvey--Zavoina R² of `X` for the latent index, `Var(Φ⁻¹(p(X)))/(1 + Var(Φ⁻¹(p(X))))`; `μ²` is the share of the remaining variance that `A` explains | part1 `eq:mz_r2` |
| `η̂²_k` | `\hat\eta_k^2` | McKelvey--Zavoina R² of the probit regression of `D_k` on `Φ⁻¹(p̂_k(X))` with the cross-fitted `p̂_k`; equals `v̂_k/(1+v̂_k)` and estimates `η²_{D*_k~X}` | appendix-montecarlo `subsec:app:covariate_r2` (named in part2 `subsec:confounding_choice`) |
| `θ_s`, short statistical estimand | `\theta_s` | `E[τ_s(X) ℓ(Z_s)]`, the target with `A` omitted | part1 `eq:theta_s_weighted` |
| bias bound | | right-hand side of the OVB formula at the chosen inputs, with `\|ρ\|` in place of `ρ`; the only name for this object | part1 `subsec:bias-envelope`, sentence after Theorem `thm:ovb_identity` |
| identified set | `[\theta_-,\theta_+]` | interval between the bound endpoints under the chosen inputs; for aggregates `[\theta_{\mathrm{agg},-},\theta_{\mathrm{agg},+}]` | part1, sentence after `eq:intro_bound_endpoints_mu` |
| equivalent confounding strength of the covariates | `Equiv.\ strength of $X$` (column head of the estimate tables) | smallest common value of `μ²_k` and `R²_{Y−g_s~g−g_s,k}` at which, under `ρ = 1`, the bias bound of the constant learner reaches the change of the estimate due to the covariates; equals `RV_μ` of the estimate without covariates with the estimate with covariates as null value | appendix2-dobkin `subsec:appdx_dobkin_learners` |
| GATE, `G` | `G` | ATE for the units with `(D, X) ∈ G`, for a set `G` of values of `(D, X)`; `ℓ = 𝟏{(D,X) ∈ G}/P((D,X) ∈ G)`. Groups may involve `D` (the ATE, ATT and ATU are special cases), unlike the `X`-only groups of LSS Example 2. The set `G` is local to part1 and is a different object from the cohort variable `G_i` of part2 | part1 Table `tab:lookup_binary`, table notes |
| `α`, `α_s`, long and short Riesz representer | `\alpha`, `\alpha_s` | functions with the Riesz property for every square-integrable `f` | part1 `eq:theta_product_form` and the sentence after it |

## Rule: code names stay out of the paper

Function, argument and variable names from `src/` never appear in the paper's prose or formulas. Describe the design in math. In code, name variables after the object in the tables below (`theta_s`, `mu2`, `n_obs`).

---

## 1. Indices and sets

| Symbol | Meaning |
|---|---|
| `i` | Unit |
| `t` | Calendar time |
| `g` | Cohort — first treatment period |
| `T` | Panel length |
| `k = (g, t₀, t₁, c)` | Cell index: cohort × base period × evaluation period × control-group label |
| `K` | Random cell index with stacking weights `(w_k)` |
| `c ∈ {NT, NYT}` | Control group: never-treated vs. not-yet-treated |
| `e = t₁ − g` | Event-time horizon (`e = 0` in the adoption period, `e < 0` pre-treatment cells; with the universal base period `e = −1` has no cell) |

## 2. Observables and latents

| Symbol | Meaning |
|---|---|
| `Y` | Outcome |
| `D ∈ {0,1}` | Binary treatment (Sections I–II) |
| `T_{it}` | Time-varying treatment (Section III panel) |
| `X` | Observed pre-treatment covariates |
| `A` | Unobserved confounder (the object of sensitivity analysis); in expressions that depend on `μ`, the standard normal variable of the calibration device, independent of `X` (part1, after `def:qg`) |
| `W = (Y, D, X, A)`, `W_s = (Y, D, X)` | Full / short data vectors |
| `Y(1), Y(0)` | Potential outcomes; `Y = D·Y(1) + (1−D)·Y(0)` |

## 3. Nuisance functions

**Outcome regression**
- Long: `g(d, x, a) = E[Y | D=d, X=x, A=a]`
- Short: `g_s(d, x) = E[Y | D=d, X=x]`
- Contrasts: `τ(x, a) = g(1, x, a) − g(0, x, a)`; `τ_s(x) = g_s(1, x) − g_s(0, x)`

**Propensity score**
- Short: `p(X) = Pr(D=1 | X)`
- Long (quasi-Gaussian): `p(X, A; μ) = Φ( (Φ⁻¹(p(X)) − μA) / √(1−μ²) )`
- Calibration invariant: `E[p(X, A; μ) | X] = p(X)`.

**Riesz representers**
- Long: `α(W)` with `E[ℓ · {f(1,X,A) − f(0,X,A)}] = E[f(W) · α(W)]` for every square-integrable `f` (Riesz property, LSS Lemma 1). Consequence: `θ = E[Y · α(W)]`.
- Short: `α_s(W_s)` with `E[ℓ · {f_s(1,X) − f_s(0,X)}] = E[f_s(W_s) · α_s(W_s)]` for every square-integrable `f_s`. Consequence: `θ_s = E[Y · α_s(W_s)]`.
- Projection: `α_s(W_s) = E[α(W) | W_s]`, implied by the two definitions (one moment `θ = E[Yα]` alone does not imply it).
- Binary ATE: `α_s = D/p(X) − (1−D)/(1−p(X))`.

**Weighting function** — `ℓ(R) ≥ 0`, `E[ℓ]=1`. ATE: `ℓ=1`. ATT: `ℓ = 𝟏{D=1}/p_1`. ATU: `ℓ = 𝟏{D=0}/p_0`.

## 4. Estimands

| Symbol | Meaning |
|---|---|
| `θ` | Long (target) estimand: `E[(Y(1) − Y(0)) · ℓ(R)] = E[Y · α(W)]` |
| `θ_s` | Short estimand (identified under unconfoundedness): `E[Y · α_s(W_s)]` |
| `θ − θ_s` | Omitted-variable bias — the object bounded by the sensitivity analysis |
| `θ_k` | Cellwise estimand |
| `θ_agg = Σ_k w_k θ_k` | Aggregated DiD estimand (event-study, overall ATT, subgroup) |

## 5. Sensitivity parameters (partial-R² framework)

**Nonparametric R² (Pearson correlation ratio).**
`η²_{V ~ W} = Var(E[V|W]) / Var(V) ∈ [0, 1]`.

**Partial R².**
`η²_{V ~ A | X} = (η²_{V ~ A,X} − η²_{V ~ X}) / (1 − η²_{V ~ X})` — additional explanatory power of `A` for `V` given `X`.

**The four free knobs of the bound** (LSS):

| Symbol | Role | Domain | Where it comes from |
|---|---|---|---|
| `R²_{Y − g_s ~ g − g_s}` (≡ `C²_Y`) | Outcome-side strength of `A` | `[0, 1]` | Analyst-supplied; benchmarked vs. covariates |
| `R²_{α ~ α_s}` | Treatment-side strength of `A` (estimand-specific) | `(0, 1]` | **Pinned by quasi-Gaussian `μ²` — paper's contribution 1** |
| `ρ` | Sign / correlation of OVB factors | `[−1, 1]` | Sign restriction or worst-case `\|ρ\|=1` |
| `S` | Scale = `√(E[(Y−g_s)²]) · √(E[α_s²])` | `> 0` | **Identified** — estimated from data, not assumed |

**Quasi-Gaussian calibration.**
`μ² := η²_{D* ~ A | X}` (latent treatment-index variance share). For binary ATE: `1 − R²_{α ~ α_s}(μ²) = η²_{D ~ A | X}`. A single scalar `μ² ∈ [0, 1)` pins `R²_{α ~ α_s}` across all estimand varieties via the same long propensity. Weak-overlap threshold at `μ² = 1/2`.

Cellwise versions are subscripted with `k`: `μ²_k`, `R²_{α ~ α_s, k}`, etc.

## 6. Bias bound (LSS, factored)

`|θ − θ_s|² ≤ B² = C²_Y · C²_D · S²` (achieved with equality at `ρ² = 1`).

Where `C²_D = (1 − R²_{α ~ α_s}) / R²_{α ~ α_s}`. Equivalently:

`|θ − θ_s| ≤ |ρ| · √R²_{Y − g_s ~ g − g_s} · √( (1 − R²_{α ~ α_s}) / R²_{α ~ α_s} ) · S`.

## 7. Estimators

- **DML** — cross-fitted, Neyman-orthogonal scores; nuisances via arbitrary ML. Provided by [`doubleml`](https://docs.doubleml.org/) (exact version locked in `uv.lock`).
- **Doubly-robust (DR) score** — combines outcome regression and IPW; consistent if either nuisance is correct. The DR weight is `α_s` in the DML formulation.
- **Honest DiD** — Rambachan–Roth bounds under bounded parallel-trends violations; included as a benchmark, not the primary method.

## 8. Conventions and reminders

- "difference-in-differences" / "DiD" — never "DID" or "diff-in-diff".
- Sensitivity quantities `μ²`, `R²_{α ~ α_s}`, `S` are *separate* objects. Do not collapse `μ²` and `R²_{α ~ α_s}` — they coincide only in the latent-index sense, and only for the binary-ATE estimand.
- Cell index `k` always expands as `(g, t₀, t₁, c)` — do not reorder, do not drop `c`.
