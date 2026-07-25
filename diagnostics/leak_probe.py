"""Is Part C's flat cutoff curve leakage, or genuine front-loading?

Three tests:
  clim     -- recompute climatology from a panel whose post-cutoff days are noise;
              pre-cutoff z-scores must be unchanged (stronger than the notebook's
              test, which perturbs the already-computed Z arrays).
  arm <m>  -- run a walk-forward arm at last_month = m. Adding m=3,4 finds where
              the signal actually breaks. If it never breaks, that is leakage.
  placebo <m> -- same arm, but weather is permuted ACROSS REGIONS WITHIN EACH YEAR.
              Destroys the region-weather link, preserves every other structure
              (year effects, target, folds, feature shapes). IC must collapse to 0.
              If it does not, the score is coming from something that is not weather.
"""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")

NB = "/sessions/bold-beautiful-allen/run/partc.ipynb"
mode = sys.argv[1]

nb = json.load(open(NB))
code_cells = [(i, "".join(c["source"])) for i, c in enumerate(nb["cells"])
              if c["cell_type"] == "code"]
ns = {"__name__": "__main__", "display": print}
for i, src in code_cells:
    if i <= 16:
        exec(compile(src, f"<cell {i}>", "exec"), ns)

X, Z_T, Z_R, y_rel, index = ns["X"], ns["Z_T"], ns["Z_R"], ns["y_rel"], ns["index"]
MONTH_PER_DAY = ns["MONTH_PER_DAY"]
years_arr = np.array([y for _, y in index])

# ---------------------------------------------------------------- climatology
if mode == "clim":
    print("Recomputing climatology from a panel with post-cutoff days replaced by noise.")
    print("If any pre-cutoff z-score moves, the climatology is pooling across the cutoff.\n")
    rng = np.random.default_rng(1)
    for last_month in [7, 6, 5, 4, 3]:
        post = MONTH_PER_DAY > last_month
        X_p = X.copy()
        X_p[:, post, :] = rng.normal(40, 30, size=X_p[:, post, :].shape)
        mu, sd, months = ns["compute_expanding_monthly_climatology"](
            X_p, index, var_indices=(ns["TEMP_MAX_IDX"], ns["PRECIP_IDX"]))
        ZT_p = ns["apply_monthly_zscore"](X_p, mu, sd, months, ns["TEMP_MAX_IDX"])
        ZR_p = ns["apply_monthly_zscore"](X_p, mu, sd, months, ns["PRECIP_IDX"])
        pre = ~post
        ok_T = np.allclose(Z_T[:, pre], ZT_p[:, pre], equal_nan=True)
        ok_R = np.allclose(Z_R[:, pre], ZR_p[:, pre], equal_nan=True)
        print(f"  last_month={last_month}: pre-cutoff Z_T identical={ok_T}  Z_R identical={ok_R}  "
              f"{'PASS' if (ok_T and ok_R) else 'FAIL'}")
    sys.exit(0)

# ---------------------------------------------------------------- arm runner
last_month = int(sys.argv[2])
placebo = (mode == "placebo")

ZT_use, ZR_use, X_use = Z_T.copy(), Z_R.copy(), X.copy()
if placebo:
    rng = np.random.default_rng(7)
    for yv in np.unique(years_arr):
        idx = np.where(years_arr == yv)[0]
        perm = rng.permutation(idx)
        ZT_use[idx], ZR_use[idx], X_use[idx] = Z_T[perm], Z_R[perm], X[perm]

day_mask = MONTH_PER_DAY <= last_month
ZT_arm, ZR_arm = ZT_use[:, day_mask], ZR_use[:, day_mask]
feat = ns["build_residual_features_cut"](X_use, ZT_use, ZR_use, last_month)

import xgboost as xgb
preds_s = np.full(len(index), np.nan)
preds_h = np.full(len(index), np.nan)
cands = [y for y in sorted(set(years_arr.tolist()))
         if ns["TRAIN_TEST_FLOOR_YEAR"] <= y <= ns["TEST_END_YEAR"]]

for ty in cands:
    tr, te = ns["walk_forward_year_masks"](index, ty)
    if tr is None:
        continue
    Y_tr = y_rel[tr]
    p = ns["fit_structural_stage"](Y_tr, ZT_arm[tr], ZR_arm[tr])
    yh_tr, _, _ = ns["structural_predict"](p, ZT_arm[tr], ZR_arm[tr])
    yh_te, _, _ = ns["structural_predict"](p, ZT_arm[te], ZR_arm[te])
    idx_tr = [q for q, k in zip(index, tr) if k]
    cfg = ns["tune_xgb_inner"](feat[tr].reset_index(drop=True), Y_tr - yh_tr, idx_tr)
    m = xgb.XGBRegressor(**cfg, subsample=0.8, colsample_bytree=0.8, random_state=1,
                         min_child_weight=3, gamma=0.1)
    m.fit(feat[tr].reset_index(drop=True), Y_tr - yh_tr)
    preds_s[te] = yh_te
    preds_h[te] = yh_te + m.predict(feat[te].reset_index(drop=True))


def score(pred, label):
    msk = ~np.isnan(pred)
    ics, pnl = [], []
    for ty in sorted(set(years_arr[msk])):
        s = msk & (years_arr == ty)
        if s.sum() < 3:
            continue
        r = spearmanr(pred[s], y_rel[s])[0]
        if not np.isnan(r):
            ics.append(r)
        n = int(s.sum())
        rk = pd.Series(pred[s]).rank().values
        w = (rk - (n + 1) / 2) / ((n - 1) / 2)
        w = w / np.abs(w).sum() * 2
        pnl.append(float((w * y_rel[s]).sum()))
    ics, pnl = np.array(ics), np.array(pnl)
    se = ics.std(ddof=1) / np.sqrt(len(ics))
    print(f"  {label:<28} meanIC={ics.mean():+.4f} +/- {se:.4f}   "
          f"hit={np.mean(pnl>0):.1%}  sharpe={pnl.mean()/pnl.std():+.3f}  n={len(ics)}")


tag = "PLACEBO (weather permuted)" if placebo else "REAL"
print(f"\n{tag}, last_month={last_month}, {int(day_mask.sum())} days, {feat.shape[1]} features")
score(preds_s, "structural")
score(preds_h, "hybrid")
