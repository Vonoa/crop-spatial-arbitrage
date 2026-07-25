# 02 — ML model comparison (Phase 2)

Phase 1 showed a hand-engineered index doesn't transfer across regions. This stage tested
whether a data-driven architecture could learn the latent stress function instead.

## The constraint that drives everything

Agricultural yield data gives **one observation per region, per year**. Backtesting
1999–2025 is exactly **26 independent training examples** ($N=26$). Every design choice
here is a guardrail against overfitting that sample:

- **Curated feature space ($F=6$)** — `mean_temp`, `precipitation`, `et0_evapotranspiration`,
  `soil_moisture`, `max_vpd`, `shortwave_radiation`. Chosen to map onto physical
  agronomic drivers rather than letting the model graze arbitrary weather metrics.
- **Leave-One-Year-Out CV** — target detrending and feature scaling re-fit *inside* each
  fold, so no forward-looking leakage.

## Files

| Notebook | Model |
| --- | --- |
| `GRU.ipynb` | Gated Recurrent Unit over the daily sequence |
| `MLP.ipynb` | Multilayer Perceptron on aggregated features |
| `ForestRegress.ipynb` | Random Forest Regressor |
| `SpringBarleyModelComp.ipynb` | Side-by-side comparison harness |
| `barley_yield_models.ipynb` | Baseline OLS / climatology reference |
| `Locations_Yields_Model_Param.xlsx` | Region coordinates and yield series used by these notebooks |

## Results

| Model | Out-of-sample $R^2$ | Diagnosis | Verdict |
| --- | --- | --- | --- |
| **OLS baseline** | ~0.15 – 0.20 | Low parameter variance; stable but caps the predictive ceiling | **Retained as baseline** |
| MLP | Negative / near zero | Highly sensitive to seed initialisation; won't generalise across years | Rejected |
| Random Forest | Poor | Memorises historical extremes without physical continuity | Rejected |
| GRU | Below OLS | Overfits daily temporal sequences; exposed to the $N=26$ ceiling | Rejected |

**The GRU did not beat linear OLS.** At $N=26$ the parameter density of a sequence
network causes it to fit micro weather sequences rather than the macro yearly yield
relationship. Recorded here as a defensible design takeaway: the system ships the simpler
model rather than the more impressive one.
