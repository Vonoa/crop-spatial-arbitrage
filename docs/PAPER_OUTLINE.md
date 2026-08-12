> **Superseded.** This single-paper outline has been split into
> [`PAPER1_OUTLINE.md`](PAPER1_OUTLINE.md) (full-season) and
> [`PAPER2_OUTLINE.md`](PAPER2_OUTLINE.md) (in-season). Kept for the
> "Open methodological questions" list at the bottom, which both papers draw on.

# Paper Outline — Working Paper / Portfolio Piece

**Target:** ~20–28 pages, maths-forward, written to be read by quant researchers and
recruiters. Not a journal submission — no obligation to a literature-review chapter, but
every claim must be falsifiable and every number traceable to a notebook.

**Working title options**

1. *Early-Season Weather Anomalies and Cross-Sectional Barley Yield Deviations: A Structural
   Signal and Its Tradable Limits*
2. *When a Flat Signal-Decay Curve Is Real: Permutation Testing an Agricultural
   Cross-Sectional Predictor*
3. *Structure Over Learning at N=27: A Spatial Arbitrage Signal in European Barley*

Prefer (1) for a portfolio piece — descriptive, searchable. (2) is the better title if the
methodological contribution is what you want foregrounded.

---

## The one-sentence thesis

A physically-parameterised stress model on climatological weather anomalies produces a
cross-sectional yield-ranking signal (mean per-year IC ≈ +0.16–0.20) that is fully present
by 31 March, survives a within-year permutation null at z ≈ +3.7, and supports a
diversified 25-region dollar-neutral book at a Sharpe-like +0.63 ± 0.21 — while the
XGBoost residual stage layered on top of it does **not** survive the same null and is
therefore excluded.

Everything in the paper should serve that sentence. If a section doesn't, cut it.

---

## Structure

### 1. Introduction (1.5–2 pp)

- The research question, stated exactly as posed.
- Why it decomposes into three separable sub-questions: *(a)* is there predictable
  cross-sectional yield structure in weather, *(b)* is it available before the market
  prices it, *(c)* does it survive portfolio mechanics.
- **State the negative results in the introduction.** The XGBoost exclusion and the
  no-price-data limitation go here, not in a limitations section at the back. For a
  portfolio piece this is the single highest-signal editorial choice you can make — it
  tells a reader in 90 seconds that you are not selling them anything.
- Contributions list, 4 bullets max.

### 2. Data (2 pp)

- Open-Meteo historical reanalysis; 5 daily variables; 1 March – 31 August (184 days).
- 25 regions (12 FR, 13 DE), 1974–2025 raw, 675 scored out-of-fold region-years across
  1995–2021 after climatology burn-in and minimum-region gating.
- **Effective sample size discussion — put this early and make it a formal subsection.**
  675 rows is not 675 independent observations: yield shocks are strongly correlated
  within a year, so the effective *n* for anything cross-sectional is closer to 27. This
  single point governs every standard error in the paper and pre-empts the most obvious
  referee objection. Give the variance-inflation argument explicitly.
- Table of regional coverage and start years. Note the 1979 German start and why it forces
  `MIN_REGIONS_FOR_TEST = 20`.
- Data quality: reporting gaps reindexed to explicit NaN, not silently dropped.

### 3. Target construction (2–3 pp) — *this is a maths section, treat it as one*

The target is where most agricultural yield papers leak, so derive it properly.

**3.1 Trailing-trend baseline.** For region *r*, year *y*, fit OLS on that region's own
prior 15 years (min 8 observations):

$$B_{r,y} = \hat{a}_{r,y} + \hat{b}_{r,y}\, y, \qquad
(\hat a,\hat b) = \arg\min \sum_{k=y-15}^{y-1} \big(Y_{r,k} - a - bk\big)^2$$

$$\tilde y_{r,y} = \frac{Y_{r,y} - B_{r,y}}{B_{r,y}}$$

**Include the derivation of why a trailing *mean* fails.** On a series with positive drift
*b*, a trailing mean over window *W* sits below the current level by approximately
$b(W+1)/2$, injecting a per-region constant into the target proportional to that region's
own trend rate. Show that this accounted for 75.6% of target variance — it is the most
instructive bug in the project and the derivation is three lines.

**3.2 Cross-sectional standardisation.**

$$y_{r,y} = \frac{\tilde y_{r,y} - \bar{\tilde y}_{\cdot,y}}{\mathrm{sd}_r(\tilde y_{\cdot,y})}$$

Justify: the common year shock (a Europe-wide drought) is not a spatial signal and is
un-arbitrageable in a dollar-neutral book. Removing it is not cosmetic — it is what makes
the target match the trade.

**3.3 Ordering constraint.** Standardisation must follow the climatology-validity row
drop, because dropping rows changes the cross-section being standardised against. Worth a
short remark — it demonstrates the kind of ordering bug that is invisible in output.

### 4. Feature construction (2 pp)

**4.1 Expanding climatology.** For variable *v*, region *r*, calendar month *m*, using only
prior years in a rolling window $[y-20, y-1]$ with at least 8 available:

$$\mu^v_{r,m,y} = \frac{1}{|\mathcal{P}|}\sum_{k \in \mathcal{P}_{r,y}} \overline{X^v_{r,k,m}},
\qquad
Z^v_{r,y,d} = \frac{X^v_{r,y,d} - \mu^v_{r,m(d),y}}{\sigma^v_{r,m(d),y}}$$

Two arguments to make explicitly:

- **Leak safety** — the window is strictly prior-years, per region, so a test year never
  contributes to the location/scale used to score itself.
- **Country-fingerprint removal** — this is the more interesting argument. Raw temperature
  levels differ systematically between France and Germany, so a model on raw levels learns
  a static country dummy dressed as weather. Z-scoring against each region's own history
  is what forces the model to use *anomalies* rather than *identity*. Cite the Part A
  empirical confirmation.

**4.2 Growth-stage aggregation.** Calendar-month proxies for the five phenological stages.
Be honest that these are calendar approximations, not degree-day-triggered phenology — and
flag it as the most obvious improvement (see §10).

### 5. The structural model (3–4 pp) — *the mathematical core*

$$S^T_{r,y} = \frac{\lambda_T}{|D|}\sum_{d \in D} \big[\max(Z^T_{r,y,d},\,0)\big]^{\kappa},
\qquad
S^R_{r,y} = \frac{\lambda_R}{|D|}\sum_{d \in D} \big|Z^R_{r,y,d} - c\big|$$

$$\hat y_{r,y} = \beta_0 - S^T_{r,y} - S^R_{r,y}, \qquad
\theta = (\lambda_T, \kappa, \lambda_R, c, \beta_0)$$

Each design choice needs a paragraph of agronomic *and* statistical justification:

- **Rectification** $\max(Z^T,0)$ — cool anomalies are not symmetric to hot ones for
  barley. This encodes a known asymmetry rather than asking the fit to discover it from 27
  years.
- **Curvature $\kappa \in [1,3]$** — convexity in heat stress. Discuss what $\kappa$
  actually converges to across folds, and whether the bound binds. If it pins at a
  boundary, say so.
- **V-shape in rainfall around optimum *c*** — both drought and waterlogging reduce yield;
  the model learns where the optimum sits in anomaly space rather than assuming $c=0$.
- **Five free parameters against ~27 effective observations.** Confront this directly.
  The defence is that the functional form carries the structure and the parameters only
  calibrate it — contrast with the XGBoost stage's effective parameter count, which is the
  paper's central structure-vs-learning argument.

**5.1 Huber loss.**

$$\mathcal{L}_\delta(u) = \begin{cases}
\tfrac{1}{2}u^2 & |u| \le \delta \\
\delta(|u| - \tfrac{1}{2}\delta) & |u| > \delta
\end{cases}$$

Derive the influence function and show it is bounded — that is the whole argument for
using it. With 27 years, one 1976-style catastrophic drought under squared loss dominates
the fit. Quantify: give the leverage of the single worst year under L2 versus Huber. Also
note $\delta = 1.0$ is in cross-sectional-σ units, so it has a natural interpretation
rather than being an arbitrary hyperparameter.

**5.2 Optimisation.** L-BFGS-B, box constraints, single start from
$(1.0, 1.5, 1.0, 0.0, \mathrm{median}(Y))$. **Be honest that the objective is non-convex**
in $\kappa$ and that a single start does not guarantee a global optimum — then report a
multi-start check, or flag it as a known gap. Reviewers and quant interviewers will look
for exactly this.

### 6. Validation protocol (2 pp)

- Expanding-window walk-forward, one test year at a time, minimum 8 training years.
- **Both stages refit inside every fold.** State plainly that an earlier draft fit
  structural parameters once on the full sample and reported in-sample performance — and
  that this is the most common failure mode in the genre.
- Hard temporal floor at 1974; pre-floor rows seed climatology only and are never scored.
- Nested inner-split hyperparameter selection for the XGBoost arm, training-years only.

**6.1 Metrics — derive them, don't just name them.**

Rank weights, per year with *n* regions:

$$w_i = \frac{\mathrm{rank}(\hat y_i) - \frac{n+1}{2}}{\frac{n-1}{2}}, \qquad
\tilde w_i = \frac{2 w_i}{\sum_j |w_j|}$$

so $\sum_i \tilde w_i = 0$ (dollar-neutral) and $\sum_i |\tilde w_i| = 2$ (gross exposure
2). State the key property: **rank weights make the book invariant to any monotone
transformation of the model output**, including residual per-year level bias. That is a
deliberate robustness choice, not an incidental one.

$$\Pi_y = \sum_i \tilde w_i\, y_{i,y}, \qquad
\text{Sharpe-like} = \frac{\overline{\Pi}}{\mathrm{sd}(\Pi)}, \qquad
\mathrm{se} \approx \frac{1}{\sqrt{n_{\text{years}}}}\sqrt{1 + \tfrac{1}{2}\mathrm{SR}^2}$$

Show where ±0.211 comes from. A reader who can see the error bar derived cannot accuse you
of hiding behind a point estimate.

### 7. Results I — in-season decay (2–3 pp)

- The six-arm cutoff table (31 Mar → 31 Aug).
- **Frame the flat curve as a problem before framing it as a finding.** A flat decay curve
  is the textbook signature of leakage. Say so, then spend the section earning the right to
  the alternative interpretation.
- Paired t-tests across arms — paired because year effects dwarf arm effects. Show the
  arithmetic on why unpaired testing would be underpowered here.
- Conclusion: arms are statistically indistinguishable, so choose the earliest.

### 8. Results II — the three leakage tests (3 pp) — *the paper's strongest section*

Structure it as a ladder, where each test rules out what the previous one could not:

1. **Feature perturbation.** Replace post-cutoff days with noise; require bit-identical
   features. Rules out: features mechanically reading the future. Cannot rule out: a
   non-weather scoring channel.
2. **Climatology recompute.** Perturb the raw panel, rebuild climatology from scratch,
   compare pre-cutoff z-scores. Max difference exactly `0.00e+00`. Rules out: the
   climatology pooling across the cutoff. **Include the false-FAIL story** — running it on
   the post-drop panel produces a spurious failure because the available prior years
   change. That anecdote demonstrates test-design competence better than a passing result
   does.
3. **Within-year permutation null.** Permute which region receives which weather row,
   within each calendar year. Preserves target, fold structure, year effects, feature
   marginals, cross-section size — destroys only the region↔weather correspondence.
   Real IC +0.158 vs. null +0.013 ± 0.040, z = +3.66, 0 exceedances in 23 draws.

**Give the permutation test its own subsection with a proper exchangeability argument.**
State the null formally, state what is held fixed and why, and be explicit that with
N=20–23 draws the achievable p-value floor is $1/(N+1)$ — so the z-score, not the
exceedance count, carries the inference.

**8.1 The XGBoost verdict.** Same test, opposite outcome: z = +1.05 to +1.37, 3 exceedances
in 23 draws. Note it passed a naive t-test against zero. This is the paper's punchline —
**a t-test against zero is not a test of a machine-learning pipeline**, because the
pipeline's own selection machinery generates apparent skill under the null. Include the
side-by-side plot of both stages against their nulls; it is the single most persuasive
figure in the project.

### 9. Results III — the tradable layer (3 pp)

- Book A: 25-region cross-sectional, threshold sweep.
- **The threshold result deserves a derivation, not just a table.** Mean spread rises
  monotonically with threshold (+0.402 → +0.517) and hit rate rises (63% → 74%) — so
  extreme predictions genuinely are more reliable — yet the Sharpe-like ratio falls,
  because with *k* independent-ish positions the numerator grows like the conditional mean
  while the denominator grows like $1/\sqrt{k}$. Write that out. It generalises well beyond
  this project and is the kind of thing an interviewer will push on.
- Book B: FR vs DE aggregate. **Report it as a designed failure.** One bet per year, and
  because `y_rel` is demeaned across the pooled cross-section the spread is close to twice
  the French aggregate — a single directional bet, not a spread. Explain the standard error
  on a 27-observation hit rate (≈9.6pp) so nobody over-reads it.
- Turnover ≈2.5 against gross exposure 2; costs are not binding for an annually-resetting
  signal. Show the arithmetic.

### 10. What this does not establish (1.5 pp)

Lift the README's four points and formalise them:

- No price data; yield-to-price elasticity is assumed and swept, not measured. Give the
  swept range and the literature range (~1–3, regime-dependent).
- Regional yield ≠ deliverable basis; the relevant elasticity is yield-to-*basis*.
- Physical arbitrage bounds the spread at transport cost — an unmodelled band that
  truncates the right tail of the payoff distribution. Sketch the truncation.
- 27 annual observations. Restate the ±0.211 and describe the Part D table as an upper
  bound.

Add one the README doesn't have: **the model was developed and diagnosed on the same 27
years it is evaluated on.** Walk-forward controls temporal leakage within a run, but the
decision to use Huber loss, to rectify heat, and to drop XGBoost were all made after
looking at these years. There is no held-out era. Say it.

### 11. Research history — what was tried and rejected (2 pp)

Compressed from the archive, but keep the diagnoses, since they are what makes it useful:

| Approach | Outcome | Why it failed |
|---|---|---|
| Hand-engineered CSI | $R^2 < 0.15$ on uncalibrated regions | One fixed relationship can't span climate zones |
| OLS baseline | $R^2 \approx 0.15$–$0.20$ | Retained — low parameter variance, but caps the ceiling |
| MLP | ≈0 / negative OOS | Seed-sensitive at N=26 |
| Random Forest | Poor OOS | Memorises extremes without physical continuity |
| GRU | Below OLS | Parameter density fits daily micro-sequences, not annual outcomes |
| GBM/CatBoost iterations | Led to the two-stage design | Established structure-first pattern |
| XGBoost residual stage | Inside its own permutation null | Apparent skill was pipeline artefact |

The through-line: **every increase in model capacity made things worse, and the diagnostic
that revealed it got stricter each time.** State that as the paper's methodological
conclusion.

### 12. Future work (1 pp)

See §"Open methodological questions" below — pick the 4–5 strongest for the paper and put
the rest in the repo.

### Appendices

- A: Full parameter tables per fold ($\lambda_T$, $\kappa$, $\lambda_R$, $c$ over time —
  a stability plot here is worth a lot).
- B: Region list, coordinates, coverage.
- C: Reproduction instructions, cache behaviour, runtime.
- D: Permutation test implementation notes.

---

## What to leave OUT

Actively cut these — a portfolio paper is judged on density:

- **A literature review.** You're not making a novelty claim. Two paragraphs of positioning
  in the introduction, cited inline, is enough.
- **Tutorial explanations of standard methods.** Do not explain what Spearman correlation
  or gradient boosting is. Assume a reader who knows both and wants to see what *you* did
  with them.
- **Code listings in the body.** Equations in the body, code in the repo. At most one
  short pseudo-code block for the permutation loop.
- **The Open-Meteo API ingestion machinery.** Caching, resumability and rate limits are
  engineering, not research. One sentence plus an appendix line.
- **Every archived notebook version.** §11's table is enough; the archive READMEs carry the
  detail.
- **SHAP plots.** The stage they'd explain is the stage you excluded. Including them
  undercuts §8.1.
- **Any UK/Scotland results.** Scope is FR+DE. Mentioning a fourth region set you didn't
  carry through invites "why not?" for no benefit.
- **Speculative P&L in currency units.** You have no price data. Everything stays in
  yield-anomaly and sigma units. Converting to euros anywhere in the paper destroys the
  credibility that §10 buys you.
- **Hedged language about the XGBoost result.** Don't write "the residual stage showed
  limited additional skill." Write that it sits inside its own null and was removed.

---

## Open methodological questions

You mentioned wanting to revisit this as your statistics and mathematics deepen. These are
the specific places where a stronger toolkit would plausibly change a conclusion — ordered
by expected value, not difficulty.

**1. The effective sample size problem is the binding constraint.** Everything else is
downstream. Worth investigating: block bootstrap over years, and whether a hierarchical /
partial-pooling model (region-level parameters shrunk toward a shared prior) buys you
statistical power that the current pooled fit throws away. This is the highest-leverage
change available and it is a Bayesian multilevel model in about 40 lines of Stan or NumPyro.

**2. Uncertainty on the structural parameters.** You currently report point estimates from
L-BFGS-B with no interval. The Huber M-estimator has a standard sandwich covariance
estimator; deriving and reporting it would let you say whether $\kappa$ is actually
identified or whether the data is indifferent between $\kappa=1.2$ and $\kappa=2.4$. Cheap
to do, and it materially strengthens §5.

**3. Non-convexity in $\kappa$.** Single-start optimisation on a non-convex objective. A
multi-start or basin-hopping check, plus a profile-likelihood plot over $\kappa$, would
close this. If the profile is flat, that's itself a finding about identifiability.

**4. Calendar months as phenology proxies.** Replacing fixed month windows with
degree-day-accumulation-triggered stage boundaries makes the model genuinely agronomic and
would let stages shift with the season — which is precisely when the signal should matter
most. This is the change most likely to *increase* measured skill.

**5. Truncation vs. climatological fill at the cutoff.** Currently the 31 March arm
averages over 31 days and the full arm over 184, so the arms differ in the effective
sample behind each feature as well as in information content. Filling unobserved days with
the climatological expectation would make the arms dimensionally comparable and isolate the
information effect cleanly. Part C explicitly flags this as untested.

**6. The flat decay curve deserves a positive explanation, not just a defence.** You have
shown it isn't leakage. You have not shown *why* March weather is as informative as August
weather. Candidate mechanism: establishment-period soil moisture sets the yield ceiling and
later stress only realises it. Testing that — e.g. via a mediation-style decomposition, or
by checking whether March-conditional variance in the target actually is lower — would turn
a defended anomaly into a result.

**7. Multiple-testing across the six arms.** Six arms, each tested against zero. The
permutation test partly handles this, but a formal treatment (Romano–Wolf stepdown, or a
joint null over arms) would be more defensible than six marginal p-values.

**8. Distribution-free inference on the Sharpe-like ratio.** The ±0.211 uses a normal
approximation. With 27 observations and visibly fat-tailed annual outcomes, a stationary
bootstrap or a studentised interval would be more honest.

**9. Regime dependence.** 1995–2021 spans a warming trend. A test for parameter stability
over time — Chow-style break tests, or simply plotting fold-wise $\hat\theta$ — would
reveal whether the stress function itself is drifting. Appendix A already gives you the
data for this.

**10. Alternative loss functions matched to the objective.** You optimise Huber loss on the
level, but you are scored on rank IC. A direct rank-based or pairwise objective
(Spearman-surrogate, or a differentiable ranking loss) aligns training with evaluation.
Whether it helps at this sample size is an open question — and a clean, self-contained
experiment.
