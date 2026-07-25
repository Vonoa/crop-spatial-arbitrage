# 04 — UK + France regional expansion (Part A, v1 → v6)

The first genuinely multi-country build: UK, Scotland and France scored as one
cross-section. Superseded by
[`../../notebooks/PartA_Spatial_Arbitrage_UK_FR_DE_v7.ipynb`](../../notebooks/PartA_Spatial_Arbitrage_UK_FR_DE_v7.ipynb),
which adds Germany and fixes two bugs found here.

## Iteration log

| Notebook | What changed |
| --- | --- |
| `Spatial_Arbitrage_UK+FR.ipynb` | First combined two-country panel |
| `PartA_Spatial_Arbitrage_UK+FR.ipynb` | Restructured into the Part A pipeline shape |
| `..._v2.ipynb` | Panel caching and resumable weather fetch |
| `..._v3_physics_stress.ipynb` | Structural agronomic stress features added |
| `..._v4_country_fallback.ipynb` | Fallback when a region has insufficient prior years for climatology |
| `..._v5_fixed_labels.ipynb` | Label alignment fix |
| `..._v6_rank_weighted.ipynb` | Rank-weighted cross-sectional scoring |

`figures/` holds the presentation charts produced from this build.

## Two bugs that v7 fixes

Both are worth reading before trusting any number in this folder:

1. **`GROWTH_STAGES` used fixed day-index slices** that don't line up with calendar
   months — only `establishment` was correct, by coincidence.
2. **Every downstream plot and backtest used an in-sample refit** (`xgb_final.predict()`
   on its own training data) for "predicted vs actual" visuals. That always looks better
   than real skill.

The charts in `figures/` inherit issue 2. They are kept as a record of the presentation
work, not as evidence of performance — use the out-of-fold numbers in Parts C and D instead.
