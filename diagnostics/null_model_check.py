"""Null-model diagnostics for Part B v2.

Question: is the v2 headline IC / Sharpe coming from WEATHER, or from a static
per-region bias that persists in the cross-sectionally standardised target?
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr

d = np.load("/sessions/bold-beautiful-allen/run/out_v2.npz", allow_pickle=True)
regions, years = d["regions"], d["years"]
y_rel, y_pct = d["y_rel"], d["y_pct"]
preds_hybrid, preds_struct = d["preds_hybrid"], d["preds_structural"]
scored = ~np.isnan(preds_hybrid)

FLOOR, END, MIN_TRAIN, MIN_REG = 1974, 2025, 8, 20
all_years = sorted(set(years.tolist()))

# ---------------------------------------------------------------- null model
# For each test year, predict each region's MEAN y_rel over training years only.
# Zero weather information. Pure "this region tends to beat the cross-section".
preds_bias = np.full(len(y_rel), np.nan)
for ty in [y for y in all_years if FLOOR <= y <= END]:
    if len(set(regions[years == ty])) < MIN_REG:
        continue
    if all_years.index(ty) < MIN_TRAIN:
        continue
    tr, te = years < ty, years == ty
    means = pd.Series(y_rel[tr]).groupby(regions[tr]).mean()
    preds_bias[te] = [means.get(r, 0.0) for r in regions[te]]

both = scored & ~np.isnan(preds_bias)
print(f"rows: scored={scored.sum()}  null-model overlap={both.sum()}")
print(f"scored years: {sorted(set(years[scored]))[0]}-{sorted(set(years[scored]))[-1]}")
print(f"panel years: {min(all_years)}-{max(all_years)}")


def rank_weighted(sub_pred, sub_true):
    n = len(sub_pred)
    if n < 3:
        return np.nan
    ranks = pd.Series(sub_pred).rank().values
    w = (ranks - (n + 1) / 2) / ((n - 1) / 2)
    w = w / np.abs(w).sum() * 2
    return float((w * sub_true).sum())


def report(name, preds):
    m = scored & ~np.isnan(preds)
    ic_pooled, _ = spearmanr(preds[m], y_rel[m])
    per_year_ic, pnl = [], []
    for ty in sorted(set(years[m])):
        s = m & (years == ty)
        if s.sum() < 3:
            continue
        r, _ = spearmanr(preds[s], y_rel[s])
        if not np.isnan(r):
            per_year_ic.append(r)
        pnl.append(rank_weighted(preds[s], y_rel[s]))
    pnl = np.array([p for p in pnl if not np.isnan(p)])
    print(f"{name:<38} pooledIC={ic_pooled:+.4f}  meanIC={np.mean(per_year_ic):+.4f}  "
          f"hit={np.mean(pnl > 0):.1%}  spread={pnl.mean():+.4f}  sharpe={pnl.mean()/pnl.std():+.4f}")
    return preds


print("\n--- IC and rank-weighted backtest, out-of-fold ---")
report("Hybrid (structural + XGBoost)", preds_hybrid)
report("Structural only", preds_struct)
report("NULL: static per-region train-mean", preds_bias)

# how much of the hybrid prediction is just region identity?
m = scored
df = pd.DataFrame(dict(region=regions[m], year=years[m], pred=preds_hybrid[m], y=y_rel[m]))
region_mean = df.groupby("region")["pred"].transform("mean")
ss_between = ((region_mean - df["pred"].mean()) ** 2).sum()
ss_total = ((df["pred"] - df["pred"].mean()) ** 2).sum()
print(f"\nShare of hybrid-prediction variance explained by region identity alone: "
      f"{ss_between / ss_total:.1%}")

ry = pd.DataFrame(dict(region=regions[m], y=y_rel[m]))
rm = ry.groupby("region")["y"].mean().sort_values()
print(f"\nPer-region mean of y_rel (target) across scored rows -- if these are far "
      f"from 0 the target carries a persistent static tilt:")
print(f"  min={rm.min():+.3f} ({rm.index[0]})   max={rm.max():+.3f} ({rm.index[-1]})   "
      f"sd across regions={rm.std():.3f}")

# residual IC after removing the static tilt from BOTH pred and target
resid_pred = preds_hybrid.copy()
resid_true = y_rel.copy()
for r in set(regions[m]):
    sel = m & (regions == r)
    resid_pred[sel] -= np.nanmean(preds_hybrid[sel])
    resid_true[sel] -= np.nanmean(y_rel[sel])
ic_resid, _ = spearmanr(resid_pred[m], resid_true[m])
print(f"\nPooled IC after de-meaning BOTH prediction and target per region "
      f"(removes static tilt, leaves only year-to-year weather variation): {ic_resid:+.4f}")
