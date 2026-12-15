# Why the parallel-trends violation can be *larger* after conditioning on X

This note explains a feature of the parallel-trends decomposition figure in
[`notebooks/example_bounds.ipynb`](../notebooks/example_bounds.ipynb)
(`figures/example_plots/parallel_trends_nt_att_*`): the **solid** line (the
part of the violation that survives conditioning on $X$ — the bias the
covariate-adjusted estimator actually inherits) is sometimes larger in
magnitude than the **dotted** line (the raw cohort-vs-never-treated violation
an unconditional pre-trends plot would show).

## The decomposition

The raw violation is the sum of two channels, and conditioning on $X$ removes
only one of them — with no guarantee about signs. Per loading amplitude
component $k$, with $m_k(X) = \mathbb{E}[\mathrm{amp}_k \mid X]$:

$$
\underbrace{\mathbb{E}[\mathrm{amp}_k A \mid g] - \mathbb{E}[\mathrm{amp}_k A \mid \mathrm{NT}]}_{\text{raw (dotted)}}
= \underbrace{\mathbb{E}_{X|g}\big[m_k(X)\,\big(\mathbb{E}[A \mid X, g] - \mathbb{E}[A \mid X, \mathrm{NT}]\big)\big]}_{\text{within-}X\text{ tilt (solid, survives)}}
+ \underbrace{\big(\mathbb{E}_{X|g} - \mathbb{E}_{X|\mathrm{NT}}\big)\big[m_k(X)\,\mathbb{E}[A \mid X, \mathrm{NT}]\big]}_{\text{composition (removed)}}
$$

(both sides enter the figure through the same basis gap
$\Delta b_k(t) = b_k(u_t) - b_k(u_{g-1})$, scaled by $\gamma$).

The composition term is **signed** — it is not a nonnegative "extra" on top of
the within-$X$ confounding. When it has the opposite sign of the within-$X$
tilt, the two channels partially cancel in the unconditional comparison: the
dotted line understates the genuine confounding. Conditioning on $X$ strips out
the masking composition piece and exposes the full within-$X$ tilt, so the
solid line ends up larger in magnitude. Covariate adjustment removes whatever
trend difference is predictable from $X$, regardless of whether that piece was
inflating or offsetting the total.

## Why this DGP produces both orderings

- **The within-$X$ tilt is cohort-symmetric.** The quasi-Gaussian selection
  channel gives $\mathbb{E}[A \mid X, g] - \mathbb{E}[A \mid X, \mathrm{NT}]
  \approx -0.65$ at $\mu^2 = 0.15$, nearly constant in $X$ and nearly identical
  across cohorts, so the surviving part is roughly
  $-0.65 \cdot \mathbb{E}_{X|g}[m_k(X)]$ — the same sign for every cohort
  within a component.
- **The composition term flips across cohorts.** The group propensity logits
  (`_f_ps_groups_heterogeneous` in
  [`src/did_sensitivity/dgps/dgp_confounded_did.py`](../src/did_sensitivity/dgps/dgp_confounded_did.py))
  use rotated *and sign-flipped* archetypes of the base coefficient vector, so
  different cohorts shift the $(X_1, X_2, X_3)$ distribution — and hence
  $\mathbb{E}_{X|g}[m_k]$ — in opposite directions relative to the
  never-treated group. For some cohorts that shift reinforces the within-$X$
  tilt (dotted larger than solid); for others it offsets it (dotted smaller
  than solid).
- **The ordering can also flip across calendar time within one cohort.** The
  two components mix differently — the sine amplitude $a_i$ is driven by
  $(X_1, X_2)$, the cosine tilt $c_i$ by $X_3$ — and each is multiplied by its
  own basis-gap entry $\Delta b_k(t)$, so at some $t$ the components cancel in
  the raw line but not in the conditional one.

## Takeaway

An unconditional pre-trends plot can look *more benign* than the bias the
covariate-adjusted estimator actually inherits, because covariate composition
can happen to mask genuine within-$X$ confounding. A flat raw pre-trend is
therefore not evidence that the adjusted estimate is unbiased — which is the
argument for reporting the sensitivity bounds.

## Implementation in the notebook (checked 2026-09-03)

The figure cell in
[`notebooks/example_bounds.ipynb`](../notebooks/example_bounds.ipynb) computes
the two lines as follows; every step was cross-checked against the formulas
above.

Both curves are population quantities and both are computed on the
$n = 100{,}000$ oracle draw, so the gap between them is the composition channel
and nothing else.

**Dotted (raw violation).** Group–time means of the DGP's exported
`latent_factor_effect` column, which is exactly $L_{it} A_i$
([`dgp_confounded_did.py`](../src/did_sensitivity/dgps/dgp_confounded_did.py),
`latent_factor_effect = A * latent_loading`): cohort mean minus never-treated
mean, re-centered at the base period $t = g-1$. This estimates
$\mathbb{E}[L_{it}A_i \mid g] - \mathbb{E}[L_{it}A_i \mid \mathrm{NT}]$ with
$O(1/\sqrt{n_g})$ error at $n_g \approx 25{,}000$.

**Solid (within-$X$ tilt).** Computed on the separate $n = 100{,}000$ oracle
draw, unit-level (first-period rows), as a direct plug-in of the display
formula:

| Code | Symbol | Source of exactness |
|---|---|---|
| `m_amp = expected_loading_amplitude(static[list(DEFAULT_X_COLS)])` | $m_k(X_i)$ | `dgp_confounded_did.expected_loading_amplitude`: 64-node probabilists' Hermite quadrature over the amplitude noise, the same function the oracle's short outcome model uses |
| `mean_a_given_group[..., g_col]` and `[..., -1]` | $\mathbb{E}[A \mid X_i, g]$, $\mathbb{E}[A \mid X_i, \mathrm{NT}]$ | `oracle._expected_confounder_given_group`: Gauss–Hermite integration of the *exact* long multinomial over $A \sim N(0,1)$; the short multinomial is deterministic in $X$, and the group columns are ordered adoption-first, **NT last** |
| `(m_amp[in_g] * tilt[:, None]).mean(axis=0)` | $\mathrm{str}_k = s^{\mathrm{cond}}_{k,g}$ | the display formula, averaged over the cohort's units |
| `loading_basis(t_grid / t_grid.max())` | $b_k(u_t)$, $u_t = t/(T{-}1)$ | single source of truth for the time factors; the $1/\sqrt{2}$ lives inside $b_k$ |
| `gamma * (basis_grid - basis_grid[base]) @ strength` | $\gamma \sum_k \Delta b_k(t)\,\mathrm{str}_k$ | same base period $g-1$ as the dotted line |

The only approximation error in the solid line is the two quadratures and
Monte Carlo averaging over the cohort's units of the $100{,}000$-unit draw.

**Why the conditional means and not the realized values.** Averaging the
realized $\mathrm{amp}_{k,i} A_i$ over cohort units, and the realized
$\mathrm{amp}_{k,i}$ against $\mathbb{E}[A \mid X_i, \mathrm{NT}]$, estimates
the same quantity — this was the earlier implementation. It is valid by the
loading family contract: each amplitude is an $X$-index plus *private* noise,
independent of $(A, \text{assignment})$ given $X$, so
$\mathbb{E}[\mathrm{amp}_k A \mid X, G] = m_k(X)\,\mathbb{E}[A \mid X, G]$ and
realized amplitudes average to $m_k(X)$ against any function of $X$ within a
cohort. The plug-in above is that estimator's Rao-Blackwellization — its
conditional expectation given $\{X_i, G_i\}$ — so it has the same target and
strictly smaller variance. Switching moved the strengths by $0.002$–$0.014$,
inside the old route's own sampling error.

What is *not* a valid shortcut is evaluating $m_k$ by dropping the amplitude
noise. The links are nonlinear, so
$\mathbb{E}[\tanh(\eta + s\nu)] \neq \tanh(\eta)$; there is no closed form
(contrast the propensity side's $\mathbb{E}[\Phi(\eta + sZ)] = \Phi(\eta/\sqrt{1+s^2})$,
which is what makes the quasi-Gaussian calibration analytic). By Jensen the
shortcut shrinks $m_k$ toward zero by up to $\approx 0.004$ ($k = 1$) and
$\approx 0.009$ ($k = 2$) at $s = 0.15$ — a systematic error larger than the
Monte Carlo noise it would remove.

**Why both lines use the oracle draw.** The dotted line previously came from
the rendered $n = 5000$ panel, to show what a pre-trends plot of that panel
would display. But there it moves by up to $0.15$ against a composition channel
of only $0.20$–$0.56$ — noise on exactly the difference that carries the
message, and the figure's sole remaining error once the solid line became
exact.
