# 03 — Gradient boosting / CatBoost iterations

Six successive passes at a boosted-tree formulation of the spatial arbitrage signal,
run after the Phase 2 comparison in [`../02_ml_model_comparison`](../02_ml_model_comparison).

`Spatial_Arbitrage_GBM.ipynb` → `_v5.ipynb`, in order. `catboost_info/` holds the
training logs CatBoost writes automatically (kept only as a record; not an input to
anything).

## What these established

- Boosted trees on the raw feature panel behave like the Random Forest did — they find
  in-sample structure that doesn't survive out-of-fold at this sample size.
- Ranking / cross-sectional framing of the target was more stable than predicting yield
  levels directly. This carried forward into Part A's rank-weighted scoring.
- The workable pattern was **structure first, learner second**: fit a physically
  motivated stress model, then let a boosted learner work only on the residual. That
  became Part B's two-stage design.

## Why superseded

Superseded rather than rejected outright — the two-stage descendant lives in
[`../../notebooks/PartB_Hybrid_Structural_XGBoost_FR_DE_v2.ipynb`](../../notebooks/PartB_Hybrid_Structural_XGBoost_FR_DE_v2.ipynb).

The postscript is worth knowing: Part C's permutation test later placed the XGBoost
residual stage **inside its own null** at every in-season cutoff (z = +1.05 to +1.37,
3 exceedances in 23 draws), while the structural stage sat 3.7–5.9 sd outside it. The
learned stage is therefore excluded from the tradable layer in Part D. The boosting line
of work ends here, honestly.
