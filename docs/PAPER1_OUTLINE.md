# Paper 1 — Full-Season

**Title:** *Predicting Regional Barley Yield Deviations from Weather Anomalies: Structural
and Learned Models Under a Permutation Null*

**Research question**

> Can regional barley yield deviations be predicted from weather data — and does the
> prediction hold up when you break the link between a region and its weather?

Second clause is the one the paper actually spends its pages on. Both are answerable with
full-season data; neither touches timing or trading, which is Paper 2's job.

*Maths: see [`PAPER1_MATHS.md`](PAPER1_MATHS.md), section-numbered to match this outline.*

**Target length:** 12–14 pages. This is the methods paper — it owns the machinery, and
Paper 2 cites it rather than re-deriving it.

**Scope:** everything observed. Full 1 Mar – 31 Aug window, France + Germany, 25 regions.
Only runnable after harvest, so the trade here is a **hindcast upper bound**, not a
strategy. State that in the abstract.

**One-sentence thesis:** A five-parameter physically-parameterised stress model on
climatological weather anomalies produces an out-of-fold cross-sectional yield-ranking
signal (mean per-year IC +0.158, s.e. 0.053) that sits 3.7σ outside a within-year
permutation null — while the XGBoost residual stage layered on top of it sits *inside* the
same null, despite passing a conventional t-test, and is therefore excluded.

---

## 1. Introduction — 1.5 pp

- Research question stated as posed; note it splits into "is there signal" (this paper) and
  "is it early enough to trade" (Paper 2).
- **Negative results in the introduction, not a back-page limitations section.** XGBoost
  exclusion and the no-price-data caveat go here. Highest-signal editorial choice in the
  paper — tells a reader in 90 seconds you are not selling anything.
- Two paragraphs of positioning, cited inline. No literature-review chapter.
- Contributions: 4 bullets max.

## 2. Data — 1.5 pp

- Open-Meteo reanalysis, 5 daily variables, 184 days, 25 regions (12 FR / 13 DE),
  1974–2025 raw → 675 scored out-of-fold region-years across 1995–2021.
- **Effective sample size as a formal subsection.** 675 rows ≠ 675 observations; yield
  shocks correlate strongly within year, so effective *n* for anything cross-sectional
  ≈ 27. Give the variance-inflation argument explicitly — it governs every standard error
  in both papers.
- Coverage table; the 1979 German start and why it forces `MIN_REGIONS_FOR_TEST = 20`.
- Gaps reindexed to explicit NaN, never silently dropped.

## 3. Target construction — 2 pp *(maths section)*

**3.1 Trailing-trend baseline.** OLS on the region's own prior 15 years (min 8):
$B_{r,y}=\hat a+\hat b y$, $\tilde y_{r,y}=(Y_{r,y}-B_{r,y})/B_{r,y}$.

**3.2 Why a trailing mean fails — include the derivation.** On a series with drift *b*, a
trailing mean over window *W* sits below current level by ≈ $b(W+1)/2$, injecting a
per-region constant proportional to that region's own trend rate. Accounted for **75.6% of
target variance**. Three lines of algebra; most instructive bug in the project.

**3.3 Cross-sectional standardisation.** Removing the common year shock is not cosmetic —
a Europe-wide drought is un-arbitrageable in a dollar-neutral book, so removing it is what
makes the target match the trade.

**3.4 Ordering constraint.** Standardisation must follow the climatology-validity row drop.
Short remark; demonstrates the class of bug invisible in output.

## 4. Features — 1.5 pp

**4.1 Expanding climatology.** Rolling prior-years window $[y-20,y-1]$, min 8, per region
per calendar month. Two arguments:

- *Leak safety* — strictly prior years, so a test year never contributes to its own scaling.
- *Country-fingerprint removal* — raw FR/DE temperature levels differ systematically, so a
  model on levels learns a country dummy dressed as weather. Z-scoring against each
  region's own history forces **anomalies over identity**. This is the more interesting
  argument; give it the space.

**4.2 Growth-stage aggregation.** Calendar-month proxies for five phenological stages. Be
honest they are calendar approximations, not degree-day-triggered phenology → §9.

## 5. The structural model — 3 pp *(mathematical core)*

$$S^T=\tfrac{\lambda_T}{|D|}\sum_d[\max(Z^T_d,0)]^{\kappa},\quad
S^R=\tfrac{\lambda_R}{|D|}\sum_d|Z^R_d-c|,\quad
\hat y=\beta_0-S^T-S^R$$

One paragraph each, agronomic *and* statistical:

- **Rectification** — cool anomalies aren't symmetric to hot ones for barley. Encodes a
  known asymmetry rather than asking 27 years to discover it.
- **Curvature $\kappa\in[1,3]$** — report what it converges to across folds and whether the
  bound binds. If it pins at a boundary, say so.
- **V-shaped rainfall around fitted optimum *c*** — drought and waterlogging both hurt; the
  model learns where the optimum sits rather than assuming $c=0$.
- **Five free parameters vs ~27 effective observations.** Confront directly. Defence: the
  functional form carries the structure, parameters only calibrate. Contrast with XGBoost's
  effective parameter count — this is the paper's central argument.

**5.1 Huber loss.** Derive the influence function, show it's bounded — that is the whole
argument. Quantify the leverage of the single worst year under L2 vs Huber. Note δ = 1.0 is
in cross-sectional σ units, so it has a natural interpretation.

**5.2 Optimisation.** L-BFGS-B, box constraints, single start. **Be honest the objective is
non-convex in κ** and a single start doesn't guarantee a global optimum — then report a
multi-start check or flag it as a known gap. Interviewers look for exactly this.

## 6. Validation protocol — 1.5 pp

- Expanding-window walk-forward, one test year at a time, min 8 training years.
- **Both stages refit inside every fold.** State plainly that an earlier draft fit
  structural parameters once on the full sample — the genre's most common failure mode.
- Hard temporal floor 1974; pre-floor rows seed climatology only, never scored.
- Nested inner-split hyperparameter selection for the XGBoost arm, training years only.

**6.1 Metrics, derived not named.** Rank weights
$w_i=\frac{\mathrm{rank}(\hat y_i)-\frac{n+1}{2}}{\frac{n-1}{2}}$, normalised to
$\sum\tilde w_i=0$, $\sum|\tilde w_i|=2$. Key property: **rank weights make the book
invariant to any monotone transform of model output**, including residual per-year level
bias — a deliberate robustness choice. Show where the ±0.211 error bar comes from
($\mathrm{se}\approx\frac{1}{\sqrt{n}}\sqrt{1+\tfrac12\mathrm{SR}^2}$).

## 7. The validation ladder — 3 pp *(strongest section; Paper 2 cites this wholesale)*

Structure as a ladder where each test rules out what the previous could not.

1. **Feature perturbation** — post-cutoff days replaced with noise, features required
   bit-identical. Rules out mechanical future-reading. Cannot rule out a non-weather channel.
2. **Climatology recompute** — perturb raw panel, rebuild from scratch, compare z-scores.
   Max difference exactly `0.00e+00`. **Include the false-FAIL story** — run on the
   post-drop panel it produces a spurious failure because available prior years change.
   That anecdote shows test-design competence better than a pass does.
3. **Within-year permutation null** — own subsection with a proper exchangeability
   argument. Permute which region gets which weather row within each year; preserves
   target, folds, year effects, feature marginals, cross-section size; destroys only the
   region↔weather correspondence. Real IC +0.158 vs null +0.013 ± 0.040, **z = +3.66, 0
   exceedances in 23 draws**. State the null formally and note the p-value floor is
   $1/(N+1)$ at N = 23 draws — so the **z-score, not the exceedance count, carries the
   inference**.

**7.1 The XGBoost verdict — the punchline.** Same test, opposite outcome: z = +1.05 to
+1.37, 3 exceedances in 23. It *passed* a naive t-test against zero. **A t-test against zero
is not a test of a machine-learning pipeline**, because the pipeline's own selection
machinery generates apparent skill under the null. Side-by-side null plot — single most
persuasive figure in the project. No hedged language: it sits inside its null and was removed.

## 8. Full-season book — 1.5 pp *(explicitly an upper bound)*

> ⚠ **This does not exist yet.** Part D runs the book at the 31 March cutoff only. Either
> re-run Part D's Book A on full-season features to produce this section, or cut §8 and let
> Paper 1 end at the validation ladder. Do not write §8 from the 31 March numbers.

- Structural-only, 25-region dollar-neutral cross-section on full-season features.
- Report as **the ceiling the in-season paper is measured against**, not as a strategy —
  it requires post-harvest information. One sentence forward-referencing Paper 2, which
  builds the book that is actually implementable.
- Everything in yield-anomaly / σ units. **No currency P&L anywhere.**

## 9. What this does not establish — 1 pp

- No price data; yield-to-price elasticity assumed, not measured (literature ~1–3,
  regime-dependent).
- Regional yield ≠ deliverable basis; relevant elasticity is yield-to-*basis*.
- Physical arbitrage bounds the spread at transport cost — unmodelled band truncating the
  right tail.
- 27 annual observations; restate ±0.211.
- **New, and the one the README lacks:** the model was developed and diagnosed on the same
  27 years it is evaluated on. Walk-forward controls temporal leakage *within* a run, but
  the decisions to use Huber, to rectify heat, and to drop XGBoost were all made after
  looking at these years. **There is no held-out era.** Say it plainly.

## 10. Research history — 1.5 pp

Keep the diagnoses, compress everything else.

| Approach | Outcome | Why it failed |
|---|---|---|
| Hand-engineered CSI | $R^2<0.15$ on uncalibrated regions | One fixed relationship can't span climate zones |
| OLS baseline | $R^2\approx0.15$–$0.20$ | Retained — low parameter variance, caps the ceiling |
| MLP | ≈0 / negative OOS | Seed-sensitive at N = 26 |
| Random Forest | Poor OOS | Memorises extremes without physical continuity |
| GRU | Below OLS | Parameter density fits daily micro-sequences, not annual outcomes |
| GBM/CatBoost | Led to two-stage design | Established structure-first pattern |
| XGBoost residual | Inside its own null | Apparent skill was pipeline artefact |

Through-line and methodological conclusion: **every increase in model capacity made things
worse, and the diagnostic that revealed it got stricter each time.**

## 11. Future work — 0.5 pp

Four items only, rest to the repo: hierarchical partial pooling for the effective-*n*
problem; sandwich covariance on the Huber M-estimator (is κ actually identified?);
multi-start / profile-likelihood over κ; degree-day phenology instead of calendar months.

## Appendices

A: fold-wise parameter table + stability plot. B: region list and coverage.
C: reproduction, cache, runtime. D: permutation implementation notes.

---

## Cut list

Literature review · tutorial explanations of Spearman or gradient boosting · code listings
in the body (one pseudo-code block for the permutation loop, max) · Open-Meteo ingestion
machinery (one sentence + appendix line) · every archived notebook version · **SHAP plots**
(they'd explain the stage you excluded — including them undercuts §7.1) · any UK/Scotland
results · currency P&L · hedged language about the XGBoost result.
