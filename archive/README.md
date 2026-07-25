# Archive — what was tried, and what didn't work

Everything in this folder is **superseded**. It is kept deliberately, in chronological
order, because the negative results are the point: each stage was abandoned for a
specific, measurable reason, and those reasons are what shaped the production model in
[`../notebooks/`](../notebooks).

Nothing here is maintained. Paths inside these notebooks refer to the old flat repo
layout and will not run without adjustment.

| Folder | Stage | Verdict |
| --- | --- | --- |
| [`01_csi_hand_engineered/`](01_csi_hand_engineered) | Deterministic Crop Stress Index (heat / drought / *Ramularia*) fitted by hand | **Rejected** — $R^2 < 0.15$ outside the calibration region |
| [`02_ml_model_comparison/`](02_ml_model_comparison) | GRU, MLP, Random Forest vs. an OLS baseline under LOOCV | **All three rejected** — none beat OLS at $N=26$ |
| [`03_gbm_catboost_iterations/`](03_gbm_catboost_iterations) | Gradient boosting / CatBoost sweep, six iterations | **Superseded** — folded into the Part A/B structural + XGBoost design |
| [`04_uk_fr_regional_expansion/`](04_uk_fr_regional_expansion) | UK + France two-country build, v1 → v6 | **Superseded** by Part A v7 (UK + FR + DE) |
| [`05_superseded_notebooks/`](05_superseded_notebooks) | Earlier drafts of current notebooks | **Superseded** by the v2/v7 files in `notebooks/` |

## The through-line

Read in order, the archive tells one story:

1. **Hand-engineered physics doesn't transfer.** A stress function calibrated on one
   region encodes that region's soil, cultivar mix and management. Moving it 500 km
   breaks it.
2. **Throwing capacity at the problem doesn't fix it either.** With one yield
   observation per region per year, the sample is ~26 rows. Sequence models memorise
   daily weather noise instead of learning the yearly macro relationship.
3. **The fix was structure, not capacity.** The production model keeps a physically
   motivated structural stage and only lets a learner touch the residual — and Part C's
   permutation test then showed even that residual stage sits inside its own null, so
   it was dropped from the tradable layer entirely.
