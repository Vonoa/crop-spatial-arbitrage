"""Why does the cross-sectional target carry a huge persistent per-region tilt,
and does a trailing-TREND baseline remove it?

Hypothesis: y_pct = (Y - trailing MEAN of own prior years) / trailing mean is
biased upward for regions on a strong upward yield trend, because a backward
mean systematically lags a trending series. Cross-sectionally standardising
then bakes that bias into a persistent rank ordering.
"""
import numpy as np, pandas as pd
from openpyxl import load_workbook

XLSX = "/sessions/bold-beautiful-allen/run/Locations_Yields_Model_Param_UK_FR_DE.xlsx"
PANEL = "/sessions/bold-beautiful-allen/run/panel_cache_uk_fr_scot_de.npz"
SHEETS = ["French_Yields", "German_Yields"]
MIN_TRAIL = 8          # match CLIMATOLOGY_MIN_YEARS-ish history requirement
TREND_WINDOW = 15      # years of history for the trailing linear fit


def load_blocks(ws):
    rows, blocks, hdr, cur = list(ws.iter_rows(values_only=True)), [], None, []
    for row in rows:
        if row[0] is None:
            if row[1] is not None and isinstance(row[1], str):
                if hdr is not None and cur:
                    blocks.append((hdr, cur))
                hdr, cur = [c for c in row if c is not None], []
            continue
        if hdr is None:
            continue
        cur.append(row)
    if hdr is not None and cur:
        blocks.append((hdr, cur))
    return blocks


wb = load_workbook(XLSX, data_only=True)
dfs = []
for sh in SHEETS:
    for hdr, rows in load_blocks(wb[sh]):
        n = len(hdr)
        df = pd.DataFrame([r[:n + 1] for r in rows], columns=["Year"] + hdr).set_index("Year")
        df.index = df.index.astype(int)
        dfs.append(df)
yield_df = pd.concat(dfs, axis=1, join="outer").sort_index()
yield_df = yield_df.reindex(range(yield_df.index.min(), yield_df.index.max() + 1))

pan = np.load(PANEL, allow_pickle=True)
index_raw = list(zip(pan["regions"].tolist(), pan["years"].tolist()))
index_raw = [(r, y) for r, y in index_raw if r in set(yield_df.columns)]

df = pd.DataFrame(index_raw, columns=["Region", "Year"])
df["Yield"] = [yield_df.loc[y, r] for r, y in index_raw]
df = df.sort_values(["Region", "Year"]).reset_index(drop=True)


def trailing_trend_pred(s, window=TREND_WINDOW, min_obs=MIN_TRAIL):
    """For each row, fit OLS yield~year on that region's prior `window` years and
    EXTRAPOLATE to the current year. Uses strictly prior years only."""
    vals = s.values.astype(float)
    yrs = np.arange(len(vals), dtype=float)
    out = np.full(len(vals), np.nan)
    for i in range(len(vals)):
        lo = max(0, i - window)
        yh, xh = vals[lo:i], yrs[lo:i]
        ok = ~np.isnan(yh)
        if ok.sum() < min_obs:
            continue
        b, a = np.polyfit(xh[ok], yh[ok], 1)
        out[i] = a + b * yrs[i]
    return pd.Series(out, index=s.index)


g = df.groupby("Region")["Yield"]
df["trail_mean"] = g.transform(lambda s: s.shift(1).expanding().mean())
df["trail_trend"] = g.transform(trailing_trend_pred)

df["y_mean_base"] = (df["Yield"] - df["trail_mean"]) / df["trail_mean"]
df["y_trend_base"] = (df["Yield"] - df["trail_trend"]) / df["trail_trend"]


def xs_standardize(sub):
    mu, sd = sub.mean(), sub.std()
    return (sub - mu) / (sd if sd > 1e-8 else 1e-8)


for col in ["y_mean_base", "y_trend_base"]:
    d = df.dropna(subset=[col]).copy()
    d = d[d.groupby("Year")[col].transform("count") >= 20]      # comparable cross-sections
    d = d[(d["Year"] >= 1988) & (d["Year"] <= 2021)]            # v2's scored window
    d["rel"] = d.groupby("Year")[col].transform(xs_standardize)
    per_region = d.groupby("Region")["rel"].mean()
    # variance decomposition of the relative target
    between = ((d.groupby("Region")["rel"].transform("mean") - d["rel"].mean()) ** 2).sum()
    total = ((d["rel"] - d["rel"].mean()) ** 2).sum()
    print(f"\n=== baseline: {col} ===")
    print(f"  rows={len(d)}  years={d.Year.min()}-{d.Year.max()}")
    print(f"  raw target mean={d[col].mean():+.4f}  (a trend-lagged baseline shows up as a positive mean)")
    print(f"  per-region mean of relative target: sd across regions = {per_region.std():.3f}")
    print(f"    most positive: {per_region.idxmax()} {per_region.max():+.3f}")
    print(f"    most negative: {per_region.idxmin()} {per_region.min():+.3f}")
    print(f"  share of relative-target variance that is BETWEEN regions (static tilt): {between/total:.1%}")
    print(f"  -> a zero-weather 'always rank regions by their historical tilt' strategy "
          f"captures this share.")
