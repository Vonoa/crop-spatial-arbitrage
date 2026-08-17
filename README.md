# I AM CURRENTLY CREATING THE REPORTS AND PAPERS TO GO WITH THIS WORK - APOLOGIES


# Multi-Region Barley Spatial Arbitrage Signal

Predicting regional spring-barley yield deviations from weather data, and testing whether
those predictions arrive early enough — and cleanly enough — to support a directional
spatial spread trade.

> **Research question**
> Can regional crop yield deviations be predicted from environmental conditions early
> enough in the growing season to capture directional spatial arbitrage signals before the
> broader market prices them in?

**Short answer:** yes for the signal, with caveats on the trade. A structural agronomic
model reaches a mean per-year IC of **+0.16 to +0.20** out-of-fold across 27 years, and
that skill is **already present by 31 March** — five months before harvest. It survives
three separate leakage tests including a permutation null. The tradable layer built on it
returns a Sharpe-like **+0.63 ± 0.21**, positive at roughly 3 standard errors but resting
on an unmeasured yield-to-price elasticity. The learned (XGBoost) stage does *not* survive
its own null and is excluded from the trade.

---

## Repository map

| Path | Contents |
| --- | --- |
| [`notebooks/`](notebooks) | The current notebooks — Parts B, C, D and the write-up. Start here. (Part A lives in [`archive/`](archive).) |
| [`data/`](data) | Region coordinates, yield series and model parameters (`.xlsx`) |
| [`results/`](results) | Out-of-fold fold results, backtests, sweeps (`.csv`) and figures |
| [`docs/`](docs) | Paper outlines and the derivations behind Paper 1 |
| [`diagnostics/`](diagnostics) | Standalone leakage, permutation and null-model probes |
| [`archive/`](archive) | Every earlier approach, with a README per stage explaining why it was abandoned |
| `cache/` | Weather API pulls and built panels. Regenerable, git-ignored, safe to delete. |

## The pipeline

The project splits along the line the research question implies: **full-season** models
(everything observed, only runnable after harvest) and **in-season** models (cut off
mid-season, before the market knows the outcome).

### Part A — `PartA_Spatial_Arbitrage_UK_FR_DE_v7.ipynb`
Panel construction across UK, Scotland, France and Germany. Weather ingestion from
Open-Meteo (cached and resumable), calendar-month growth stages, structural stress
features, rank-weighted cross-sectional scoring.

### Part B — `PartB_Hybrid_Structural_XGBoost_FR_DE_v2.ipynb`
The permanent **full-season** reference model, France + Germany. Two stages: a structural
agronomic stress model (Huber-loss fit) plus an XGBoost residual learner. Walk-forward
validated on an explicit per-year expanding window, scored as a dollar-neutral
cross-sectional spread. Climatology is expanding and prior-years-only, per region.

### Part C — `PartC_InSeason_Cutoff_Study_FR_DE.ipynb`
How much of the signal survives if you have to generate it *before* the season ends?

Structural arm, mean per-year IC over 27 out-of-fold years:

| Cutoff | Days observed | Features | Mean IC | s.e. | p vs 0 |
| --- | --- | --- | --- | --- | --- |
| 31 Aug (full) | 184 | 25 | +0.158 | 0.053 | 0.006 |
| 31 Jul | 153 | 21 | +0.199 | 0.056 | 0.001 |
| 30 Jun | 122 | 17 | +0.160 | 0.055 | 0.007 |
| 31 May | 92 | 13 | +0.148 | 0.060 | 0.019 |
| 30 Apr | 61 | 13 | +0.165 | 0.056 | — |
| 31 Mar | 31 | 9 | +0.183 | 0.053 | — |

The curve is **flat across five months** — an arm seeing only March performs as well as
the full season. A flat curve is also the classic signature of leakage, so it was tested
three ways:

- **Feature perturbation** — post-cutoff days replaced with noise; all features
  bit-identical. Pass.
- **Climatology recompute** — perturb the raw panel, rebuild climatology from scratch,
  compare pre-cutoff z-scores. Max difference exactly `0.00e+00`. Pass.
- **Permutation null** — the decisive one. Weather permuted across regions within year:
  real IC +0.158 against a null of +0.013 ± 0.040 (z = +3.66, 0 exceedances in 23 draws).

The same permutation test is what condemns the XGBoost stage: it sits *inside* its own
null at every cutoff (z = +1.05 to +1.37, 3 exceedances in 23 draws) while the structural
stage sits 3.7–5.9 sd outside.

### Part D — `PartD_Spatial_Arbitrage_Layer_FR_DE.ipynb`
What you would actually trade, and whether it survives portfolio mechanics and costs.
Structural model only, 31 March cutoff, 675 out-of-fold region-years across 1995–2021,
pooled Spearman IC +0.112.

**Book A — cross-sectional, 25 regions**

| Threshold | Positions/yr | Mean spread (σ) | sd | Sharpe-like | Hit rate | Max DD |
| --- | --- | --- | --- | --- | --- | --- |
| 0.00 | 24.0 | +0.402 | 0.636 | **+0.632** | 63.0% | −0.87 |
| 0.25 | 20.2 | +0.427 | 0.667 | +0.641 | 66.7% | −0.92 |
| 0.50 | 15.9 | +0.445 | 0.745 | +0.597 | 63.0% | −1.02 |
| 0.75 | 11.8 | +0.470 | 0.845 | +0.556 | 66.7% | −1.46 |
| 1.00 | 7.9 | +0.517 | 1.011 | +0.511 | 74.1% | −1.83 |

Thresholding **does not help**, and the reason is informative: mean spread rises
monotonically with the threshold (+0.402 → +0.517) and so does hit rate (63% → 74%), so
the model's extreme predictions genuinely are more reliable. But volatility rises faster
than the mean. Diversification across all 25 positions beats conviction concentration —
trade the whole cross-section. Costs are not the binding constraint; turnover is ~2.5
against gross exposure 2, as expected for a signal that resets annually.

## What this does not establish

Stated up front rather than buried:

- **No price data.** Everything is in yield-anomaly units. Converting to a return needs a
  yield-to-price elasticity, which is *assumed*, not measured, and swept in Part D.
  Literature values for cereal supply shocks run ~1–3 and are strongly regime-dependent.
- **Regional yield ≠ futures contract.** Euronext contracts price a delivery basis, not a
  region, so the relevant elasticity is yield-to-*basis* — smaller and noisier than
  yield-to-flat-price.
- **The short leg is bounded by transport cost.** If a spatial spread widens past the cost
  of moving grain, physical arbitrage closes it. That band is not modelled.
- **27 annual observations.** The ±0.211 error bar on the Sharpe-like figure is what that
  sample size buys. Treat the Part D table as an upper bound, not an estimate.

---

## Getting started

```bash
git clone https://github.com/Vonoa/crop-spatial-arbitrage.git
cd crop-spatial-arbitrage

python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt

jupyter lab notebooks/
```

Run **Part A first** — it builds and caches the weather panel into `cache/` that Parts B,
C and D all read. The first run pulls from the Open-Meteo API and takes a while; it is
resumable, and subsequent runs are served from cache.

`cache/` is git-ignored, so a fresh clone has no cached panel and Part A will rebuild it.

---

## Research history

Every stage below is preserved in [`archive/`](archive), with a README explaining what was
tried and why it was dropped.

### Phase 1: hand-engineered CSI baseline
A deterministic **Crop Stress Index** over daily weather (1 March – 31 August, 184 days),
targeting three environmental risks:

1. **Heat stress** — threshold-based degree-day accumulation.
2. **Drought stress** — localised $P - ET_0$ moisture balance index.
3. **Disease risk (*Ramularia*)** — rolling multi-day humidity and shortwave radiation
   thresholds with biological lags.

##### System architecture and data flow
<img width="1335" height="1820" alt="Flowchart (2)" src="https://github.com/user-attachments/assets/a19fb853-fef2-4d50-b142-aaabf2606a29" />

**Why it fails in production.** Mathematically sound, but calibrating across geographic
zones revealed high structural noise. Extended back to 1999, regional regressions gave
$R^2 < 0.15$ on uncalibrated secondary regions. A single fixed hand-engineered
relationship cannot capture localised non-linear weather sensitivity elsewhere, which
makes the cross-regional signal unreliable.
→ [`archive/01_csi_hand_engineered`](archive/01_csi_hand_engineered)

### Phase 2: machine learning framework
Could a data-driven architecture learn the latent stress function instead?

**The small-data challenge.** One yield observation per region per year. 1999–2025 is
exactly **26 independent training examples** ($N=26$). Guardrails:

- **Curated feature space ($F=6$)** — `mean_temp`, `precipitation`, `et0_evapotranspiration`,
  `soil_moisture`, `max_vpd`, `shortwave_radiation`, chosen to map onto physical
  agricultural drivers rather than arbitrary weather metrics.
- **Leave-One-Year-Out CV** — target detrending and feature scaling re-fit *inside* each
  fold, so no forward-looking leakage.

| Model | Out-of-sample $R^2$ | Diagnosis | Verdict |
| --- | --- | --- | --- |
| **OLS baseline** | ~0.15 – 0.20 | Low parameter variance; stable but caps the predictive ceiling | **Retained as baseline** |
| MLP | Negative / near zero | Seed-sensitive; won't generalise across years | Rejected |
| Random Forest | Poor out-of-sample | Memorises historical extremes without physical continuity | Rejected |
| GRU | Below OLS | Overfits daily temporal sequences; hits the $N=26$ ceiling | Rejected |

The GRU did not beat linear OLS. At $N=26$ the parameter density of a sequence network
makes it fit micro weather sequences rather than macro yearly yield indicators. The system
ships the simpler model rather than the more impressive one.
→ [`archive/02_ml_model_comparison`](archive/02_ml_model_comparison)

### Phase 3: structure first, learner second
Boosted-tree iterations established the workable pattern — a physically motivated
structural stage with a learner confined to the residual, which became the Part B design.
Part C then showed even that residual stage fails its own permutation null, so the
tradable layer in Part D is structural-only.
→ [`archive/03_gbm_catboost_iterations`](archive/03_gbm_catboost_iterations),
[`archive/04_uk_fr_regional_expansion`](archive/04_uk_fr_regional_expansion)

---

## Data source

Daily weather from the [Open-Meteo](https://open-meteo.com/) historical reanalysis API.
Regional yield series and model parameters are in [`data/`](data).
