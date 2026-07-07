"""
Barley CSI (Crop Stress Index) vs Yield — Single-Region Model
===============================================================

Refactored from the multi-region version. Key changes:

  1. SINGLE REGION ONLY. All Region/Reigon groupby, per-region fallback
     calibration, and cross-region summary logic has been removed.
  2. Preprocessing (missing-data handling) is now separate from feature
     engineering, with a tiered strategy instead of a blunt "drop the
     whole year if fewer than 150 days" rule:
       - short gaps (<= SHORT_GAP_DAYS)  -> same-location interpolation
       - longer gaps                     -> cross-location fill (mean of
                                             other stations, same date)
       - still-missing days              -> left as NaN; tracked via a
                                             per-year coverage_fraction
                                             instead of silently dropped
  3. An MLP baseline (scikit-learn MLPRegressor) has been added alongside
     the original OLS trend+CSI fit. It trains on the *disaggregated* CSI
     components (heat / drought / ramularia / coverage) rather than a
     single composite scalar, which is the concrete fix for "too many
     fixed variables, can't capture nonlinearity."
  4. Shared math (year-detrending, R^2) has been pulled into two small
     helper functions instead of being duplicated in the OLS fit and the
     nonlinearity diagnostic.

Expected workbook sheets (single region):
  Locations    -> Location_Name, Latitude, Longitude, Weight
  Yields       -> Year, Yield
  Model_Params -> one row: HEAT_THRESHOLD, ALPHA_DROUGHT, RAMULARIA_LAG, Z_THRESHOLD
"""

import numpy as np
import pandas as pd
import openmeteo_requests
import requests_cache
import time
from retry_requests import retry
from scipy import stats
from scipy.optimize import curve_fit
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut

# ---------------------------------------------------------------------------
# 0. CONFIG
# ---------------------------------------------------------------------------
EXCEL_PATH = "Locations_Yields_Model_Param.xlsx"

# COMPATIBILITY SHIM: the workbook itself is still in the old multi-region
# format (Locations/Model_Params have a Region column with several rows;
# Yields has one column per region instead of a single "Yield" column).
# Rather than requiring the spreadsheet to be re-shaped, the loaders below
# detect that format and filter down to REGION_NAME automatically. If/when
# the workbook is eventually trimmed to a genuine single-region layout,
# this constant becomes unused and can be deleted along with the shim
# branches (each is clearly marked "SHIM" below).
REGION_NAME = "Eastern"

GROWING_MONTHS = [3, 4, 5, 6, 7, 8]
START_YEAR = 2000
END_DATE = "2025-08-31"          # extend this each season
SHORT_GAP_DAYS = 3                # gaps <= this many days -> interpolate in time
MIN_COVERAGE_FRACTION = 0.5       # years below this coverage are flagged, not silently used

WEATHER_COLUMNS = ["Temperature", "Precipitation", "ET0"]

# ---------------------------------------------------------------------------
# 1. INITIALIZATION
# ---------------------------------------------------------------------------
cache_session = requests_cache.CachedSession('weather_single_region_cache', expire_after=-1)
retry_session = retry(cache_session, retries=2, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

HISTORICAL_URL = "https://archive-api.open-meteo.com/v1/archive"


def continuous_vulnerability(progress):
    """Season-progress weighting for heat/drought stress (0 at season edges,
    peaks mid-season). Shape constants were empirically calibrated, not
    physical constants."""
    return 6.0 * (progress ** 1.8) * ((1.0 - progress) ** 0.8)


def continuous_pathogen_gamma(progress):
    """Season-progress weighting for the Ramularia disease-pressure term."""
    return 5.2 * (progress ** 1.2) * ((1.0 - progress) ** 1.1)


# ---------------------------------------------------------------------------
# 2. LOAD CONFIG + DATA FROM THE WORKBOOK (single region)
# ---------------------------------------------------------------------------
def load_model_params(excel_path, region_name=REGION_NAME):
    """Model_Params sheet: a single row of
        HEAT_THRESHOLD, ALPHA_DROUGHT, RAMULARIA_LAG, Z_THRESHOLD
    -> {"HEAT_THRESHOLD": ..., "ALPHA_DROUGHT": ..., "RAMULARIA_LAG": ..., "Z_THRESHOLD": ...}

    SHIM: also tolerates the old multi-region layout, where this sheet has
    a Region/Reigon column and one row per region — in that case, filters
    down to `region_name`'s row instead of assuming a single-row sheet.
    """
    df = pd.read_excel(excel_path, sheet_name="Model_Params")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={"Reigon": "Region"})  # tolerate the old typo'd column name

    if "Region" in df.columns:  # SHIM: old multi-region workbook
        if region_name not in df["Region"].values:
            raise ValueError(f"'{region_name}' not found in Model_Params. Available: {list(df['Region'])}")
        df = df[df["Region"] == region_name].reset_index(drop=True)

    required = ["HEAT_THRESHOLD", "ALPHA_DROUGHT", "RAMULARIA_LAG", "Z_THRESHOLD"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Model_Params sheet is missing column(s) {missing}. Found: {list(df.columns)}")
    if len(df) == 0:
        raise ValueError("Model_Params sheet has no rows.")
    if len(df) > 1:
        print(f"  ! Model_Params has {len(df)} rows after filtering — using the first row only.")

    row = df.iloc[0]
    params = {
        "HEAT_THRESHOLD": float(row["HEAT_THRESHOLD"]),
        "ALPHA_DROUGHT": float(row["ALPHA_DROUGHT"]),
        "RAMULARIA_LAG": int(row["RAMULARIA_LAG"]),
        "Z_THRESHOLD": float(row["Z_THRESHOLD"]),
    }

    if params["HEAT_THRESHOLD"] == 0 and params["ALPHA_DROUGHT"] == 0 and params["RAMULARIA_LAG"] == 0:
        print("  ! WARNING: HEAT_THRESHOLD, ALPHA_DROUGHT and RAMULARIA_LAG are all 0 — "
              "these look like uncalibrated placeholders, not real values.")

    return params


def load_locations(excel_path, region_name=REGION_NAME):
    """Locations sheet: Location_Name, Latitude, Longitude, Weight
    -> {"locations": {name: {"lat":..., "lon":...}}, "spatial_weights": {name: weight}}

    SHIM: also tolerates the old multi-region layout, where this sheet has
    a Region/Reigon column and multiple regions' stations stacked together
    (each region's own weights summing to 1.0) — in that case, filters
    down to `region_name`'s rows before computing weights.
    """
    df = pd.read_excel(excel_path, sheet_name="Locations")
    df = df.rename(columns={"Reigon": "Region"})  # tolerate the old typo'd column name

    if "Region" in df.columns:  # SHIM: old multi-region workbook
        if region_name not in df["Region"].values:
            raise ValueError(f"'{region_name}' not found in Locations. Available: {sorted(df['Region'].unique())}")
        df = df[df["Region"] == region_name].reset_index(drop=True)

    weight_sum = df["Weight"].sum()
    if not np.isclose(weight_sum, 1.0, atol=0.01):
        print(f"  ! WARNING: location weights sum to {weight_sum:.3f}, not 1.0 — check the Locations sheet.")

    locations = {
        row.Location_Name: {"lat": row.Latitude, "lon": row.Longitude}
        for row in df.itertuples()
    }
    weights = {row.Location_Name: row.Weight for row in df.itertuples()}
    return {"locations": locations, "spatial_weights": weights}


def load_yields(excel_path, region_name=REGION_NAME):
    """Yields sheet: Year, Yield -> pd.Series indexed by Year.

    SHIM: also tolerates the old multi-region layout, where this sheet has
    one column per region (e.g. Eastern, North_East, ...) instead of a
    single Yield column — in that case, selects `region_name`'s column
    and treats it as the Yield series.
    """
    df = pd.read_excel(excel_path, sheet_name="Yields")
    first_col = df.columns[0]
    if first_col != "Year":
        df = df.rename(columns={first_col: "Year"})
    df = df.set_index("Year")

    if "Yield" not in df.columns:
        if region_name in df.columns:  # SHIM: old multi-region workbook
            df = df.rename(columns={region_name: "Yield"})
        else:
            raise ValueError(
                f"Yields sheet needs a 'Yield' column, or a '{region_name}' column to use as one. "
                f"Found: {list(df.columns)}"
            )
    return df["Yield"]


# ---------------------------------------------------------------------------
# 3. FETCH ONE LOCATION'S RAW HISTORICAL GROWING-SEASON ARCHIVE
#    (NaNs are preserved here — imputation happens later, explicitly)
# ---------------------------------------------------------------------------
def fetch_location_history(lat, lon, max_retries=5):
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": f"{START_YEAR}-03-01", "end_date": END_DATE,
        "daily": ["temperature_2m_mean", "precipitation_sum", "et0_fao_evapotranspiration"],
        "timezone": "GMT",
    }

    for attempt in range(max_retries):
        try:
            response = openmeteo.weather_api(HISTORICAL_URL, params)[0].Daily()
            break
        except openmeteo_requests.OpenMeteoRequestsError as e:
            msg = str(e)
            if "limit" in msg.lower() and attempt < max_retries - 1:
                wait = 15 * (attempt + 1)
                print(f"    ! Rate limited — waiting {wait}s before retry ({attempt + 1}/{max_retries})...")
                time.sleep(wait)
            else:
                raise

    dates = pd.date_range(
        start=pd.to_datetime(response.Time(), unit="s", utc=True),
        periods=len(response.Variables(0).ValuesAsNumpy()),
        freq=pd.Timedelta(seconds=response.Interval()),
    )
    df = pd.DataFrame({
        "Date": dates,
        "Temperature": response.Variables(0).ValuesAsNumpy(),
        "Precipitation": response.Variables(1).ValuesAsNumpy(),
        "ET0": response.Variables(2).ValuesAsNumpy(),  # NaNs preserved, no nan_to_num here
    })
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    return df[df["Month"].isin(GROWING_MONTHS)].sort_values("Date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. PREPROCESSING — tiered missing-data handling across locations
# ---------------------------------------------------------------------------
def _fill_short_gaps(series):
    """Interpolate gaps of length <= SHORT_GAP_DAYS in a single location's
    time series. Longer gaps are deliberately left as NaN here, to be
    resolved by cross-location fill instead of being smoothed over."""
    filled = series.copy()
    is_na = filled.isna()
    if not is_na.any():
        return filled

    # Identify runs of consecutive NaNs
    group_id = (is_na != is_na.shift()).cumsum()
    for _, idx in filled[is_na].groupby(group_id[is_na]).groups.items():
        if len(idx) <= SHORT_GAP_DAYS:
            filled.loc[idx] = np.nan  # ensure clean slice for interpolation
    interpolated = filled.interpolate(method="linear", limit=SHORT_GAP_DAYS, limit_area="inside")
    return interpolated


def build_daily_panel(locations):
    """Fetch every location's raw history and align them into one
    per-variable wide panel indexed by Date, columns = location names."""
    raw = {}
    for loc_name, coords in locations.items():
        print(f"  syncing {loc_name}...")
        raw[loc_name] = fetch_location_history(coords["lat"], coords["lon"])
        time.sleep(2)

    panels = {}
    for var in WEATHER_COLUMNS:
        wide = pd.DataFrame({
            loc_name: df.set_index("Date")[var]
            for loc_name, df in raw.items()
        })
        panels[var] = wide

    return panels, raw


def impute_daily_panel(panels):
    """Tiered missing-data strategy, applied per weather variable:
      1. Short gaps (<= SHORT_GAP_DAYS) -> same-location linear interpolation.
      2. Remaining gaps where at least one other location has data that
         day -> cross-location fill (mean across available locations).
      3. Still missing (all locations missing that day) -> left as NaN;
         downstream coverage_fraction will reflect this.
    Returns the imputed panels plus a per-variable count of how each tier
    contributed, for transparency.
    """
    imputed_panels = {}
    fill_report = {}

    for var, wide in panels.items():
        before_na = wide.isna().sum().sum()

        # Tier 1: same-location interpolation for short gaps
        step1 = wide.apply(_fill_short_gaps)
        tier1_filled = int(before_na - step1.isna().sum().sum())

        # Tier 2: cross-location fill using same-day mean of other locations
        row_means = step1.mean(axis=1, skipna=True)
        step2 = step1.apply(lambda col: col.fillna(row_means))
        tier2_filled = int(step1.isna().sum().sum() - step2.isna().sum().sum())

        remaining_na = int(step2.isna().sum().sum())

        imputed_panels[var] = step2
        fill_report[var] = {
            "original_missing": int(before_na),
            "filled_by_interpolation": tier1_filled,
            "filled_cross_location": tier2_filled,
            "still_missing": remaining_na,
        }

    return imputed_panels, fill_report


def panel_to_location_frames(imputed_panels):
    """Convert the imputed {variable: wide DataFrame} panels back into
    per-location daily DataFrames (Date, Temperature, Precipitation, ET0,
    Year, Month) so the rest of the pipeline can stay unchanged."""
    location_names = imputed_panels[WEATHER_COLUMNS[0]].columns
    frames = {}
    for loc_name in location_names:
        df = pd.DataFrame({var: imputed_panels[var][loc_name] for var in WEATHER_COLUMNS})
        df = df.reset_index().rename(columns={"index": "Date"})
        df["Year"] = df["Date"].dt.year
        df["Month"] = df["Date"].dt.month
        frames[loc_name] = df
    return frames


# ---------------------------------------------------------------------------
# 5. FEATURE ENGINEERING — per-location annual CSI *components*
#    (kept disaggregated so the MLP can use them individually, rather than
#    only the pre-summed composite the OLS model uses)
# ---------------------------------------------------------------------------
def compute_annual_csi_components(loc_hist_df, params):
    """Returns a DataFrame indexed by Year with columns:
        heat, drought, ramularia, csi_total, days_covered,
        days_expected, coverage_fraction
    Years are no longer dropped outright for low coverage — they are
    flagged via coverage_fraction instead, so downstream models can decide
    whether/how to down-weight them.
    """
    heat_threshold = params["HEAT_THRESHOLD"]
    alpha_drought = params["ALPHA_DROUGHT"]
    ramularia_lag = params["RAMULARIA_LAG"]

    rows = {}
    for year, year_data in loc_hist_df.groupby("Year"):
        year_data = year_data.sort_values("Date").reset_index(drop=True)
        days_expected = year_data["Date"].dt.dayofyear.max() - year_data["Date"].dt.dayofyear.min() + 1
        valid = year_data.dropna(subset=WEATHER_COLUMNS)
        days_covered = len(valid)
        coverage_fraction = days_covered / days_expected if days_expected > 0 else 0.0

        if days_covered < 10:
            # Too few real observations to compute anything meaningful —
            # skip the year entirely, but this is a much lower bar than
            # the old fixed 150-day cutoff.
            continue

        total_days = len(valid)
        temp_vals = valid["Temperature"].values
        rain_vals = valid["Precipitation"].values
        t_anom = np.maximum(0.0, temp_vals - temp_vals.mean())
        r_anom = np.maximum(0.0, rain_vals - rain_vals.mean())

        ram_interaction = np.zeros(total_days)
        k = ramularia_lag
        for d in range(total_days):
            stress_start = max(0, d - k)
            release_end = min(total_days, d + k)
            stress_window = t_anom[stress_start:d] if d > stress_start else np.array([0.0])
            release_window = r_anom[d:release_end] if release_end > d else np.array([0.0])
            ram_interaction[d] = np.mean(stress_window) * np.mean(release_window)

        cwd = 0.0
        heat_total, drought_total, ram_total = 0.0, 0.0, 0.0
        for idx, row in enumerate(valid.itertuples()):
            progress = idx / (total_days - 1) if total_days > 1 else 0.0
            v_t = continuous_vulnerability(progress)
            gamma_t = continuous_pathogen_gamma(progress)

            cwd = max(0.0, cwd + row.ET0 - row.Precipitation)
            s_heat = (max(0.0, row.Temperature - heat_threshold) ** 1.3) * v_t
            s_drought = (np.exp(alpha_drought * cwd) - 1.0) * v_t
            s_ram = ram_interaction[idx] * gamma_t * v_t

            heat_total += s_heat
            drought_total += s_drought
            ram_total += s_ram

        rows[year] = {
            "heat": heat_total,
            "drought": drought_total,
            "ramularia": ram_total,
            "csi_total": heat_total * 0.25 + drought_total * 0.55 + ram_total * 0.20,
            "days_covered": days_covered,
            "days_expected": days_expected,
            "coverage_fraction": coverage_fraction,
        }

    return pd.DataFrame(rows).T.sort_index()


# ---------------------------------------------------------------------------
# 6. COMPOSITE CSI ACROSS LOCATIONS (single region, weighted by station)
# ---------------------------------------------------------------------------
def compute_composite_csi_components(location_frames, weights, params):
    """Weighted composite of each CSI component (not just the total) across
    locations, plus a coverage-weighted composite coverage_fraction.
    Returns a DataFrame indexed by Year with columns:
        heat, drought, ramularia, csi_total, coverage_fraction
    """
    per_location = {
        loc_name: compute_annual_csi_components(df, params)
        for loc_name, df in location_frames.items()
    }

    all_years = sorted(set().union(*(df.index for df in per_location.values())))
    composite = pd.DataFrame(index=all_years, columns=["heat", "drought", "ramularia", "csi_total", "coverage_fraction"], dtype=float)

    for year in all_years:
        for col in ["heat", "drought", "ramularia", "csi_total", "coverage_fraction"]:
            weighted_sum, weight_total = 0.0, 0.0
            for loc_name, df in per_location.items():
                if year in df.index:
                    weighted_sum += df.loc[year, col] * weights[loc_name]
                    weight_total += weights[loc_name]
            composite.loc[year, col] = weighted_sum / weight_total if weight_total > 0 else np.nan

    return composite.dropna(subset=["csi_total"])


# ---------------------------------------------------------------------------
# 7. SHARED MATH HELPERS (previously duplicated between OLS fit and
#    the nonlinearity diagnostic)
# ---------------------------------------------------------------------------
def detrend_yield_by_year(years, yields):
    """Fits Yield ~ Year by OLS and returns (residuals, slope, intercept)."""
    slope, intercept = np.polyfit(years, yields, 1)
    residuals = yields - (slope * years + intercept)
    return residuals, slope, intercept


def r_squared(actual, fitted):
    ss_res = np.sum((actual - fitted) ** 2)
    ss_tot = np.sum((actual - actual.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan


# ---------------------------------------------------------------------------
# 8. OLS BASELINE — trend + CSI line fit (unchanged logic, dedup'd math)
# ---------------------------------------------------------------------------
def fit_csi_yield_line(composite_csi_series, yields):
    merged = pd.DataFrame({"CSI": composite_csi_series, "Yield": yields}).dropna()
    if len(merged) < 5:
        return {"Error": "Not enough overlapping CSI/yield years to fit a line"}

    years_sorted = sorted(merged.index)
    holdout_year = years_sorted[-1]
    train_years = years_sorted[:-1]

    train = merged.loc[train_years]
    test = merged.loc[[holdout_year]]

    train_detrend, trend_slope, trend_intercept = detrend_yield_by_year(
        train.index.values.astype(float), train["Yield"].values
    )

    beta, alpha = np.polyfit(train["CSI"].values, train_detrend, 1)

    fitted_train = trend_slope * train.index.values + trend_intercept + (alpha + beta * train["CSI"].values)
    residual_std = np.std(train["Yield"].values - fitted_train)

    csi_fitted_detrend = alpha + beta * train["CSI"].values
    csi_r_squared = r_squared(train_detrend, csi_fitted_detrend)

    return {
        "trend_slope": trend_slope,
        "trend_intercept": trend_intercept,
        "beta": beta,
        "alpha": alpha,
        "residual_std": residual_std,
        "csi_r_squared": csi_r_squared,
        "normal_avg_yield": train["Yield"].mean(),
        "train_years": train_years,
        "holdout_year": holdout_year,
        "holdout_csi": test.loc[holdout_year, "CSI"],
        "holdout_actual_yield": test.loc[holdout_year, "Yield"],
    }


def predict_yield_from_line(line_fit, year, csi_value):
    trend = line_fit["trend_slope"] * year + line_fit["trend_intercept"]
    shock = line_fit["alpha"] + line_fit["beta"] * csi_value
    return trend + shock


# ---------------------------------------------------------------------------
# 9. MLP BASELINE — trained on disaggregated CSI components
# ---------------------------------------------------------------------------
def fit_csi_yield_mlp(composite_components, yields, random_state=0):
    """Trains an MLPRegressor on [heat, drought, ramularia, coverage_fraction]
    -> year-detrended yield residual, mirroring the OLS model's target so
    the two are directly comparable.

    Given the small sample size (~20-25 years), this uses:
      - a single small hidden layer (8 units)
      - strong L2 regularization (alpha)
      - early stopping on an internal validation split
      - leave-one-out cross-validated R^2 as the primary honest metric
        (a single last-year holdout is too noisy to trust alone at this N)
    The same last-year holdout as the OLS model is also reported, for a
    direct apples-to-apples comparison.
    """
    feature_cols = ["heat", "drought", "ramularia", "coverage_fraction"]
    merged = pd.DataFrame({**{c: composite_components[c] for c in feature_cols}, "Yield": yields}).dropna()
    if len(merged) < 8:
        return {"Error": "Not enough overlapping years to train/evaluate an MLP (need 8+)."}

    years = merged.index.values.astype(float)
    X_raw = merged[feature_cols].values
    y_detrend, trend_slope, trend_intercept = detrend_yield_by_year(years, merged["Yield"].values)

    def make_model():
        return MLPRegressor(
            hidden_layer_sizes=(8,),
            activation="relu",
            alpha=1.0,               # strong L2 given small N
            early_stopping=True,
            validation_fraction=0.2,
            max_iter=2000,
            random_state=random_state,
        )

    # --- Leave-one-out CV: primary, honest performance estimate ---
    loo = LeaveOneOut()
    loo_preds = np.zeros_like(y_detrend)
    for train_idx, test_idx in loo.split(X_raw):
        scaler = StandardScaler().fit(X_raw[train_idx])
        X_train = scaler.transform(X_raw[train_idx])
        X_test = scaler.transform(X_raw[test_idx])
        model = make_model()
        model.fit(X_train, y_detrend[train_idx])
        loo_preds[test_idx] = model.predict(X_test)

    loo_r2 = r_squared(y_detrend, loo_preds)

    # --- Last-year holdout: direct comparison against the OLS model ---
    holdout_idx = np.argmax(years)
    train_idx = np.array([i for i in range(len(years)) if i != holdout_idx])
    holdout_year = years[holdout_idx]

    scaler = StandardScaler().fit(X_raw[train_idx])
    X_train = scaler.transform(X_raw[train_idx])
    X_holdout = scaler.transform(X_raw[holdout_idx:holdout_idx + 1])

    final_model = make_model()
    final_model.fit(X_train, y_detrend[train_idx])
    holdout_shock_pred = final_model.predict(X_holdout)[0]
    holdout_trend = trend_slope * holdout_year + trend_intercept
    holdout_yield_pred = holdout_trend + holdout_shock_pred

    train_fitted = final_model.predict(X_train)
    residual_std = np.std(y_detrend[train_idx] - train_fitted)

    return {
        "loo_r_squared": loo_r2,
        "trend_slope": trend_slope,
        "trend_intercept": trend_intercept,
        "residual_std": residual_std,
        "normal_avg_yield": merged["Yield"].iloc[train_idx].mean(),
        "holdout_year": holdout_year,
        "holdout_predicted_yield": holdout_yield_pred,
        "holdout_actual_yield": merged["Yield"].iloc[holdout_idx],
        "model": final_model,
        "scaler": scaler,
        "feature_cols": feature_cols,
    }


# ---------------------------------------------------------------------------
# 10. NON-LINEARITY DIAGNOSTIC (dedup'd detrend/R^2 helpers)
# ---------------------------------------------------------------------------
def mitscherlich(csi, y_max, k, csi0):
    """Diminishing-returns response: shock size rises with CSI then flattens."""
    return y_max * (1 - np.exp(-k * (csi - csi0)))


def test_csi_nonlinearity(composite_csi_series, yields, label="region"):
    merged = pd.DataFrame({"CSI": composite_csi_series, "Yield": yields}).dropna()
    n = len(merged)
    if n < 8:
        return {"Error": f"Only {n} overlapping years — too few to test curvature reliably (need 8+)."}

    years = merged.index.values.astype(float)
    csi = merged["CSI"].values

    detrend, _, _ = detrend_yield_by_year(years, merged["Yield"].values)

    beta1, alpha1 = np.polyfit(csi, detrend, 1)
    r2_linear = r_squared(detrend, alpha1 + beta1 * csi)

    coefs2 = np.polyfit(csi, detrend, 2)
    fitted2 = np.polyval(coefs2, csi)
    r2_quad = r_squared(detrend, fitted2)

    ss_tot = np.sum((detrend - detrend.mean()) ** 2)
    ss_res1 = np.sum((detrend - (alpha1 + beta1 * csi)) ** 2)
    ss_res2 = np.sum((detrend - fitted2) ** 2)
    df1, df2 = 1, n - 3
    if df2 > 0 and ss_res2 > 0:
        f_stat = ((ss_res1 - ss_res2) / df1) / (ss_res2 / df2)
        p_value = stats.f.sf(f_stat, df1, df2)
    else:
        f_stat, p_value = np.nan, np.nan

    r2_sat = np.nan
    sat_params = None
    try:
        p0 = [detrend.max() - detrend.min(), 0.1, csi.min()]
        sat_params, _ = curve_fit(mitscherlich, csi, detrend, p0=p0, maxfev=5000)
        r2_sat = r_squared(detrend, mitscherlich(csi, *sat_params))
    except RuntimeError:
        pass

    print(f"\n--- CSI non-linearity test: {label} (n={n} years) ---")
    print(f"  Linear      R^2 = {r2_linear:.3f}")
    print(f"  Quadratic   R^2 = {r2_quad:.3f}   (F={f_stat:.2f}, p={p_value:.3f})")
    if sat_params is not None:
        print(f"  Saturation  R^2 = {r2_sat:.3f}   (y_max={sat_params[0]:.3f}, k={sat_params[1]:.3f}, csi0={sat_params[2]:.3f})")
    else:
        print("  Saturation curve did not converge.")

    if not np.isnan(p_value) and p_value < 0.05:
        print(f"  -> Quadratic term IS significant (p={p_value:.3f}). Curvature looks real.")
    else:
        print("  -> Quadratic term NOT significant. Could be truly linear, or just underpowered.")

    return {
        "n_years": n, "r2_linear": r2_linear, "r2_quadratic": r2_quad,
        "f_stat": f_stat, "p_value": p_value, "r2_saturation": r2_sat,
        "saturation_params": sat_params,
    }


# ---------------------------------------------------------------------------
# 11. SERIAL CORRELATION DIAGNOSTIC
# ---------------------------------------------------------------------------
def test_csi_autocorrelation(composite_csi_series, label="region"):
    series = composite_csi_series.dropna().sort_index()
    n = len(series)
    if n < 8:
        return {"Error": f"Only {n} years — too few to assess autocorrelation reliably."}

    rho1 = series.autocorr(lag=1)
    sig_band = 1.96 / np.sqrt(n)

    print(f"\n--- CSI serial correlation: {label} (n={n} years) ---")
    print(f"  Lag-1 autocorrelation = {rho1:.3f}   (95% noise band: +/-{sig_band:.3f})")

    if abs(rho1) < sig_band:
        verdict = "NONE"
        print("  -> No meaningful persistence detected. i.i.d. resampling in the Monte Carlo is fine as-is.")
    elif rho1 > 0:
        verdict = "POSITIVE"
        print("  -> Real positive persistence: stress years cluster. i.i.d. resampling will UNDERSTATE")
        print("     tail risk — worth adding AR(1) or a block bootstrap (2-3 year blocks).")
    else:
        verdict = "NEGATIVE"
        print("  -> Real negative persistence: stress years alternate/mean-revert. Worth double-checking")
        print("     this isn't an artifact of how the composite is built.")

    return {"n_years": n, "lag1_autocorr": rho1, "significance_band": sig_band, "verdict": verdict}


# ---------------------------------------------------------------------------
# 12. PREDICTION & TRADE SIGNAL (single region, both models)
# ---------------------------------------------------------------------------
def build_signal(holdout_year, predicted_yield, normal_avg_yield, residual_std, actual_yield, z_threshold, csi_r_squared=None):
    deviation = predicted_yield - normal_avg_yield
    snr = deviation / residual_std if residual_std > 0 else np.nan

    if snr < -z_threshold:
        signal = "UNDERWEIGHT"
    elif snr > z_threshold:
        signal = "OVERWEIGHT"
    else:
        signal = "NEUTRAL"

    result = {
        "Holdout_Year": holdout_year,
        "Normal_Avg_Yield": round(normal_avg_yield, 3),
        "Predicted_Yield": round(predicted_yield, 3),
        "Actual_Yield": round(actual_yield, 3),
        "Deviation_vs_Normal": round(deviation, 3),
        "SNR": round(snr, 2),
        "Signal": signal,
    }
    if csi_r_squared is not None:
        result["CSI_R2"] = round(csi_r_squared, 3)
    return result


# ---------------------------------------------------------------------------
# 13. MAIN — single straight-line run, no region loop
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Loading config and data from {EXCEL_PATH} (region: {REGION_NAME}) ...")
    params = load_model_params(EXCEL_PATH, REGION_NAME)
    location_cfg = load_locations(EXCEL_PATH, REGION_NAME)
    yields = load_yields(EXCEL_PATH, REGION_NAME)

    print("\nModel parameters in use:")
    print(pd.Series(params).to_string())

    print("\nFetching and aligning daily weather across all stations...")
    raw_panels, _ = build_daily_panel(location_cfg["locations"])
    imputed_panels, fill_report = impute_daily_panel(raw_panels)

    print("\nMissing-data handling summary:")
    print(pd.DataFrame(fill_report).T.to_string())

    location_frames = panel_to_location_frames(imputed_panels)

    print("\nBuilding composite CSI components...")
    composite = compute_composite_csi_components(location_frames, location_cfg["spatial_weights"], params)

    low_coverage_years = composite[composite["coverage_fraction"] < MIN_COVERAGE_FRACTION].index.tolist()
    if low_coverage_years:
        print(f"\n  ! Years with <{MIN_COVERAGE_FRACTION:.0%} data coverage (treat signal there with extra caution): "
              f"{low_coverage_years}")

    test_csi_nonlinearity(composite["csi_total"], yields)
    test_csi_autocorrelation(composite["csi_total"])

    print("\n" + "=" * 90)
    print("                        OLS BASELINE (trend + composite CSI)")
    print("=" * 90)
    ols_fit = fit_csi_yield_line(composite["csi_total"], yields)
    if "Error" in ols_fit:
        print(f"  ! {ols_fit['Error']}")
    else:
        ols_pred = predict_yield_from_line(ols_fit, ols_fit["holdout_year"], ols_fit["holdout_csi"])
        ols_signal = build_signal(
            ols_fit["holdout_year"], ols_pred, ols_fit["normal_avg_yield"],
            ols_fit["residual_std"], ols_fit["holdout_actual_yield"], params["Z_THRESHOLD"],
            csi_r_squared=ols_fit["csi_r_squared"],
        )
        print(pd.Series(ols_signal).to_string())

    print("\n" + "=" * 90)
    print("                  MLP BASELINE (disaggregated CSI components)")
    print("=" * 90)
    mlp_fit = fit_csi_yield_mlp(composite, yields)
    if "Error" in mlp_fit:
        print(f"  ! {mlp_fit['Error']}")
    else:
        mlp_signal = build_signal(
            mlp_fit["holdout_year"], mlp_fit["holdout_predicted_yield"], mlp_fit["normal_avg_yield"],
            mlp_fit["residual_std"], mlp_fit["holdout_actual_yield"], params["Z_THRESHOLD"],
        )
        print(pd.Series(mlp_signal).to_string())
        print(f"\n  Leave-one-out R^2 (primary honest metric at this sample size): {mlp_fit['loo_r_squared']:.3f}")

    print("\n" + "=" * 90)
    print("CSI_R2 / LOO R^2 = how much of the DETRENDED yield variance the model explains.")
    print("Low values (< ~0.15) mean the signal is built on a weak/noisy relationship —")
    print("treat OVERWEIGHT/UNDERWEIGHT calls with real caution in that case.")