# Paper 2 — In-Season / Limited Data

**Title:** *Five Months Early: A Flat Signal-Decay Curve and the Tradable Book It Supports*

**Target length:** 10–12 pages. Shorter than Paper 1 by design — it inherits the model and
the validation machinery and spends its pages on the two things Paper 1 cannot answer.

**Scope:** the same structural model, but with the weather panel truncated at six cutoffs
from 31 March to 31 August. Structural stage only — the XGBoost exclusion is settled in
Paper 1 and is not relitigated here.

**Dependency rule:** Paper 2 **cites Paper 1 for target construction, feature construction,
the stress model, Huber loss, and the validation ladder.** It re-derives none of them. What
it does do is *re-run* the permutation null independently at every cutoff arm, because a
test that passes on 184 days of weather does not automatically pass on 31.

**One-sentence thesis:** The cross-sectional yield signal is fully present by 31 March —
statistically indistinguishable from the full-season arm across five months — and this is a
real information result rather than leakage, confirmed by re-running Paper 1's permutation
null at every arm; the resulting implementable 25-region dollar-neutral book returns a
Sharpe-like +0.632 ± 0.211 on 675 out-of-fold region-years.

---

## 1. Introduction — 1 pp

- The second half of the research question: *early enough to capture the signal before the
  market prices it in*. Paper 1 established the signal exists; timing is the whole subject
  here.
- One paragraph recap of Paper 1: model, validation, XGBoost exclusion, and the full-season
  book as the ceiling. Assume the reader hasn't read it; do not assume they will.
- **State the flat curve and the suspicion in the same breath.** A model as good in March as
  in August is either a strong result or a bug, and usually a bug. The paper's job is to
  earn the first reading.
- State the no-price-data limitation here, not at the back.

## 2. Setup, inherited — 1 pp

Compressed. One page, no derivations, forward-pointers to Paper 1 §§3–6 for each item:

- Target: trailing-trend baseline → cross-sectional standardisation.
- Features: expanding prior-years-only climatology, calendar-month stage aggregation.
- Model: rectified heat stress with fitted curvature, V-shaped rainfall around fitted
  optimum, Huber loss, five parameters.
- Validation: expanding-window walk-forward, refit every fold, rank-weighted scoring.
- **Restate the effective sample size** (675 rows, effective *n* ≈ 27) — it does more work
  in this paper than in Paper 1, because every arm-vs-arm comparison lives inside it.

## 3. Cutoff protocol — 1.5 pp *(the genuinely new methods content)*

- Six arms: 31 Mar (31 days, 9 features) → 31 Aug (184 days, 25 features). Table of days
  observed and features surviving per arm.
- **Truncation, not masking.** Post-cutoff days are dropped, so the arms differ in the
  effective sample behind each feature *as well as* in information content. The 31 Mar arm
  averages over 31 days, the full arm over 184. This is a confound and must be flagged as
  one — see §7.
- The full climatology is still built from prior years only, and is unaffected by the
  cutoff, because it never uses the test year. State this explicitly; it is the first thing
  a sceptical reader will ask.
- Feature availability gating: which of the 25 features exist at each arm and why.

## 4. Results — the decay curve — 2 pp

| Cutoff | Days | Features | Mean IC | s.e. | p vs 0 |
|---|---|---|---|---|---|
| 31 Aug (full) | 184 | 25 | +0.158 | 0.053 | 0.006 |
| 31 Jul | 153 | 21 | +0.199 | 0.056 | 0.001 |
| 30 Jun | 122 | 17 | +0.160 | 0.055 | 0.007 |
| 31 May | 92 | 13 | +0.148 | 0.060 | 0.019 |
| 30 Apr | 61 | 13 | +0.165 | 0.056 | — |
| 31 Mar | 31 | 9 | +0.183 | 0.053 | — |

- **Paired t-tests across arms** — paired because year effects dwarf arm effects. Show the
  arithmetic on why unpaired testing would be badly underpowered here.
- Conclusion: arms are statistically indistinguishable → choose the earliest, on the
  grounds that earliest is the only one that is tradable.
- **Multiple testing.** Six arms each tested against zero. Acknowledge it; note the
  permutation test partly handles it, and that a formal treatment (Romano–Wolf stepdown, or
  a joint null over arms) is the correct fix and is not done here.

## 5. Earning the interpretation — 2 pp

Same ladder as Paper 1, re-run per arm. Cite the derivations, report only outcomes.

1. **Feature perturbation** — post-cutoff days → noise, features bit-identical. Pass at
   every arm. This is the test that most directly targets the flat curve.
2. **Climatology recompute** — max difference `0.00e+00`. **Keep the false-FAIL anecdote
   here rather than in Paper 1** if it has to live in only one place: running it on the
   post-drop panel produced a spurious failure because the available prior years change.
   It shows you debug your tests, not just your code.
3. **Permutation null, re-run at every cutoff** — structural stage sits **3.7–5.9 sd**
   outside its null across arms. This is the section's actual contribution: the null result
   is not inherited from Paper 1, it is re-established under truncation.

**5.1 What the flat curve still doesn't explain.** You have shown it isn't leakage. You have
*not* shown why March weather is as informative as August weather. Give the candidate
mechanism — establishment-period soil moisture sets the yield ceiling, later stress only
realises it — and be explicit that it is untested. Defended anomaly, not yet a result.

## 6. The tradable layer — 3 pp *(this paper's payload)*

Structural only, 31 March cutoff, 675 out-of-fold region-years across 1995–2021, pooled
Spearman IC +0.112.

**6.1 Book A — cross-sectional, 25 regions.**

| Threshold | Positions/yr | Mean spread (σ) | sd | Sharpe-like | Hit rate | Max DD |
|---|---|---|---|---|---|---|
| 0.00 | 24.0 | +0.402 | 0.636 | **+0.632** | 63.0% | −0.87 |
| 0.25 | 20.2 | +0.427 | 0.667 | +0.641 | 66.7% | −0.92 |
| 0.50 | 15.9 | +0.445 | 0.745 | +0.597 | 63.0% | −1.02 |
| 0.75 | 11.8 | +0.470 | 0.845 | +0.556 | 66.7% | −1.46 |
| 1.00 | 7.9 | +0.517 | 1.011 | +0.511 | 74.1% | −1.83 |

**Derive the threshold result, don't just table it.** Mean spread rises monotonically
(+0.402 → +0.517) and hit rate rises (63% → 74%), so extreme predictions genuinely *are*
more reliable — yet Sharpe-like falls, because with *k* roughly independent positions the
numerator grows like the conditional mean while the denominator grows like $1/\sqrt{k}$.
Write the algebra out. **Diversification beats conviction**, and the argument generalises
well beyond this project.

**6.2 Book B — FR vs DE aggregate. Report as a designed failure.** One bet per year, and
because `y_rel` is demeaned across the pooled cross-section the spread is close to twice
the French aggregate — a single directional bet, not a spread. Give the standard error on a
27-observation hit rate (≈9.6 pp) so nobody over-reads it.

**6.3 Costs.** Turnover ≈2.5 against gross exposure 2. Show the arithmetic; costs are not
binding for a signal that resets annually.

**6.4 Comparison to Paper 1's full-season ceiling.** The one number a reader of both papers
wants: how much of the post-harvest book survives when you can only use March. Make this a
single explicit line. *(Blocked on running Paper 1 §8 — see the warning there. If that
section is cut, drop §6.4 too and compare on IC alone, where you already have both arms.)*

## 7. What this does not establish — 1 pp

- The four inherited limitations, stated flatly: no price data · regional yield ≠
  deliverable basis · transport cost bounds the short leg · 27 annual observations.
- **Two specific to this paper:**
  - *Truncation vs climatological fill.* Filling unobserved days with the climatological
    expectation would make the arms dimensionally comparable and isolate the information
    effect cleanly. Untested — this is the single most important open item in Paper 2.
  - *"Before the market prices it in" is asserted, not measured.* You have no market data,
    so you have not shown the market hasn't already priced March weather by 1 April. The
    honest claim is that the signal is **available** early, not that it is **unpriced**
    early. Do not blur these.
- Distribution-free inference: the ±0.211 uses a normal approximation on 27 visibly
  fat-tailed annual outcomes. A stationary bootstrap would be more honest.

## 8. Future work — 0.5 pp

Climatological fill instead of truncation · degree-day phenology (most likely change to
*increase* measured skill, since stages should shift exactly when the signal matters most) ·
mediation-style test of the establishment-moisture mechanism · rank-aligned loss (you
optimise Huber on the level but are scored on rank IC).

## Appendices

A: per-arm fold results. B: per-arm feature availability. C: permutation results by arm.
D: reproduction.

---

## Cut list

Everything in Paper 1's cut list, plus: any re-derivation of the model, Huber loss, or
climatology · the XGBoost stage (settled elsewhere — one sentence and a citation) · the
research-history table · Book B presented as anything other than a failure.
