import numpy as np
import pandas as pd
import openmeteo_requests
import requests_cache
import time
from retry_requests import retry

# ---------------------------------------------------------------------------
# 0. EXCEL WORKBOOK — single source of truth for all config + data
#    Expected sheets:
#      Locations    -> Region, Location_Name, Latitude, Longitude, Weight
#      Yields       -> Year, <one column per Region>
#      Model_Params -> Parameter, Value
# ---------------------------------------------------------------------------
EXCEL_PATH = "Locations_Yields_Model_Param.xlsx"   # <-- point this at your workbook

# ---------------------------------------------------------------------------
# 1. INITIALIZATION
# ---------------------------------------------------------------------------
cache_session = requests_cache.CachedSession('weather_multiregion_cache', expire_after=-1)
retry_session = retry(cache_session, retries=2, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

HISTORICAL_URL = "https://archive-api.open-meteo.com/v1/archive"
GROWING_MONTHS = [3, 4, 5, 6, 7, 8]
START_YEAR = 2000
END_DATE = "2025-08-31"   # extend this each season


def continuous_vulnerability(progress):
    return 6.0 * (progress ** 1.8) * ((1.0 - progress) ** 0.8)


def continuous_pathogen_gamma(progress):
    return 5.2 * (progress ** 1.2) * ((1.0 - progress) ** 1.1)


# ---------------------------------------------------------------------------
# 2. LOAD EVERYTHING FROM THE WORKBOOK
# ---------------------------------------------------------------------------
def load_model_params(excel_path):
    """Model_Params sheet: Parameter, Value -> dict with defaults as fallback.
    Tolerant of a missing header row (reads positionally instead) and of
    known typos in the Parameter column (e.g. 'Z_THRESHOL')."""
    defaults = {
        "HEAT_THRESHOLD": 18.0,
        "ALPHA_DROUGHT": 0.012,
        "RAMULARIA_LAG": 7,
        "Z_THRESHOLD": 0.75,
    }
    TYPO_MAP = {
        "Z_THRESHOL": "Z_THRESHOLD",
    }

    raw = pd.read_excel(excel_path, sheet_name="Model_Params", header=None)
    # If the first row isn't actually data (i.e. looks like a header), drop it;
    # otherwise (as in this workbook) row 0 IS data and got eaten as a header
    # by a normal read_excel call, so reading header=None and using all rows
    # is the safe path either way.
    raw.columns = ["Parameter", "Value"]

    loaded = {}
    for _, row in raw.iterrows():
        key = str(row["Parameter"]).strip()
        key = TYPO_MAP.get(key, key)
        loaded[key] = row["Value"]

    defaults.update(loaded)
    defaults["RAMULARIA_LAG"] = int(defaults["RAMULARIA_LAG"])
    return defaults


def load_region_config(excel_path):
    """Locations sheet: Region, Location_Name, Latitude, Longitude, Weight
    -> {Region: {"locations": {...}, "spatial_weights": {...}}}
    Tolerant of the 'Reigon' typo some workbooks use instead of 'Region'."""
    df = pd.read_excel(excel_path, sheet_name="Locations")
    if "Region" not in df.columns and "Reigon" in df.columns:
        df = df.rename(columns={"Reigon": "Region"})

    regions = {}
    for region, group in df.groupby("Region"):
        weight_sum = group["Weight"].sum()
        if not np.isclose(weight_sum, 1.0, atol=0.01):
            print(f"  ! WARNING: '{region}' weights sum to {weight_sum:.3f}, not 1.0 — check the Locations sheet.")

        locations = {
            row.Location_Name: {"lat": row.Latitude, "lon": row.Longitude}
            for row in group.itertuples()
        }
        weights = {row.Location_Name: row.Weight for row in group.itertuples()}
        regions[region] = {"locations": locations, "spatial_weights": weights}

    return regions


def load_regional_yields(excel_path):
    """Yields sheet: Year, <Region columns> -> DataFrame indexed by Year.
    Tolerant of the first column being unnamed (just raw year values with
    no header) rather than explicitly labelled 'Year'."""
    df = pd.read_excel(excel_path, sheet_name="Yields")
    first_col = df.columns[0]
    if first_col != "Year":
        df = df.rename(columns={first_col: "Year"})
    df = df.set_index("Year")
    df.index.name = "Year"
    return df


# ---------------------------------------------------------------------------
# 3. FETCH ONE LOCATION'S HISTORICAL GROWING-SEASON ARCHIVE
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
                wait = 15 * (attempt + 1)  # 15s, 30s, 45s, 60s...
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
        "ET0": np.nan_to_num(response.Variables(2).ValuesAsNumpy(), nan=2.0),
    })
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    return df[df["Month"].isin(GROWING_MONTHS)].sort_values("Date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. PER-LOCATION ANNUAL CSI SERIES (params now passed in, not hardcoded)
# ---------------------------------------------------------------------------
def compute_annual_csi_series(loc_hist_df, params):
    heat_threshold = params["HEAT_THRESHOLD"]
    alpha_drought = params["ALPHA_DROUGHT"]
    ramularia_lag = params["RAMULARIA_LAG"]

    annual = {}
    for year, year_data in loc_hist_df.groupby("Year"):
        total_days = len(year_data)
        if total_days < 150:
            continue

        temp_vals = year_data["Temperature"].values
        rain_vals = year_data["Precipitation"].values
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
        csi_total = 0.0
        for idx, row in enumerate(year_data.itertuples()):
            progress = idx / (total_days - 1)
            v_t = continuous_vulnerability(progress)
            gamma_t = continuous_pathogen_gamma(progress)

            cwd = max(0.0, cwd + row.ET0 - row.Precipitation)
            s_heat = (max(0.0, row.Temperature - heat_threshold) ** 1.3) * v_t
            s_drought = (np.exp(alpha_drought * cwd) - 1.0) * v_t
            s_ram = ram_interaction[idx] * gamma_t * v_t

            csi_total += (s_heat * 0.25) + (s_drought * 0.55) + (s_ram * 0.20)

        annual[year] = csi_total

    return pd.Series(annual, name="CSI")


# ---------------------------------------------------------------------------
# 5. COMPOSITE CSI FOR ONE REGION (spatial-weight blend of its locations)
# ---------------------------------------------------------------------------
def compute_region_composite_csi(region_name, region_cfg, params):
    per_location_series = {}

    for loc_name, coords in region_cfg["locations"].items():
        print(f"  [{region_name}] syncing {loc_name}...")
        hist_df = fetch_location_history(coords["lat"], coords["lon"])
        per_location_series[loc_name] = compute_annual_csi_series(hist_df, params)
        time.sleep(2)  # courtesy pause to stay under the free-tier per-minute limit

    csi_df = pd.DataFrame(per_location_series)
    weights = region_cfg["spatial_weights"]
    csi_df["Composite_CSI"] = sum(csi_df[loc] * weights[loc] for loc in weights)
    return csi_df["Composite_CSI"]


# ---------------------------------------------------------------------------
# 6. THE "GET ME THE LR LINE" FUNCTION
#    Pure regression fit: feed it a CSI series + a Yield series, get back the
#    trend line and CSI-sensitivity line. This is the bit that used to live
#    only inside Wheather_SourcingV7.py — it's now a standalone, reusable
#    function with no hidden state, so the Monte Carlo / forward script can
#    call it too instead of duplicating the fit logic.
# ---------------------------------------------------------------------------
def fit_csi_yield_line(composite_csi_series, region_yields):
    """
    Inputs:
      composite_csi_series : Year-indexed Series of Composite_CSI
      region_yields        : Year-indexed Series of Yield (same region)

    Output: dict with the fitted trend line (Yield vs Year) and the
    CSI-sensitivity line (Detrended_Yield vs CSI), plus enough info
    (residual_std, train_years, holdout_year) to score a forecast against it.
    """
    merged = pd.DataFrame({"CSI": composite_csi_series, "Yield": region_yields}).dropna()
    if len(merged) < 5:
        return {"Error": "Not enough overlapping CSI/yield years to fit a line"}

    years_sorted = sorted(merged.index)
    holdout_year = years_sorted[-1]        # most recent year = out-of-sample test
    train_years = years_sorted[:-1]

    train = merged.loc[train_years]
    test = merged.loc[[holdout_year]]

    trend_slope, trend_intercept = np.polyfit(train.index.values, train["Yield"].values, 1)
    train_detrend = train["Yield"].values - (trend_slope * train.index.values + trend_intercept)

    beta, alpha = np.polyfit(train["CSI"].values, train_detrend, 1)

    fitted_train = trend_slope * train.index.values + trend_intercept + (alpha + beta * train["CSI"].values)
    residual_std = np.std(train["Yield"].values - fitted_train)

    # Isolate how much of the DETRENDED yield variance the CSI signal alone
    # explains (mirrors the original Wheather_SourcingV7 diagnostic) — this is
    # the number that actually tells you whether CSI is doing real work in
    # this region, separate from the trend line's own explanatory power.
    csi_fitted_detrend = alpha + beta * train["CSI"].values
    ss_res_csi = np.sum((train_detrend - csi_fitted_detrend) ** 2)
    ss_tot_csi = np.sum((train_detrend - train_detrend.mean()) ** 2)
    csi_r_squared = 1 - (ss_res_csi / ss_tot_csi) if ss_tot_csi > 0 else np.nan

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
    """Apply an already-fitted line to any (year, CSI) pair -> predicted yield."""
    trend = line_fit["trend_slope"] * year + line_fit["trend_intercept"]
    shock = line_fit["alpha"] + line_fit["beta"] * csi_value
    return trend + shock


# ---------------------------------------------------------------------------
# 7. PER-REGION PREDICTION & TRADE SIGNAL (built on top of fit_csi_yield_line)
# ---------------------------------------------------------------------------
def analyze_region(region_name, composite_csi_series, region_yields, z_threshold):
    line_fit = fit_csi_yield_line(composite_csi_series, region_yields)
    if "Error" in line_fit:
        return {"Region": region_name, "Error": line_fit["Error"]}

    predicted_yield = predict_yield_from_line(line_fit, line_fit["holdout_year"], line_fit["holdout_csi"])
    normal_avg_yield = line_fit["normal_avg_yield"]
    deviation = predicted_yield - normal_avg_yield
    snr = deviation / line_fit["residual_std"] if line_fit["residual_std"] > 0 else np.nan

    if snr < -z_threshold:
        signal = "UNDERWEIGHT"
    elif snr > z_threshold:
        signal = "OVERWEIGHT"
    else:
        signal = "NEUTRAL"

    return {
        "Region": region_name,
        "Holdout_Year": line_fit["holdout_year"],
        "Normal_Avg_Yield": round(normal_avg_yield, 3),
        "Predicted_Yield": round(predicted_yield, 3),
        "Actual_Yield": round(line_fit["holdout_actual_yield"], 3),
        "Deviation_vs_Normal": round(deviation, 3),
        "SNR": round(snr, 2),
        "Signal": signal,
        "CSI_R2": round(line_fit["csi_r_squared"], 3),
    }


# ---------------------------------------------------------------------------
# 8. ONE-CALL CONVENIENCE ENTRYPOINT
#    "Give me the LR line for region X" — pulls its location config + yield
#    column from the workbook, builds the composite CSI from scratch (i.e.
#    calls Open-Meteo), and fits the line. No need to run a separate sourcing
#    script first; this is the sourcing step.
# ---------------------------------------------------------------------------
def get_region_regression(region_name, excel_path=EXCEL_PATH):
    params = load_model_params(excel_path)
    regions = load_region_config(excel_path)
    yields_df = load_regional_yields(excel_path)

    if region_name not in regions:
        raise ValueError(f"'{region_name}' not found in Locations sheet. Available: {list(regions)}")
    if region_name not in yields_df.columns:
        raise ValueError(f"'{region_name}' not found in Yields sheet. Available: {list(yields_df.columns)}")

    composite_csi = compute_region_composite_csi(region_name, regions[region_name], params)
    return fit_csi_yield_line(composite_csi, yields_df[region_name])


# ---------------------------------------------------------------------------
# 9. MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Loading config and data from {EXCEL_PATH} ...")
    params = load_model_params(EXCEL_PATH)
    regions = load_region_config(EXCEL_PATH)
    yields_df = load_regional_yields(EXCEL_PATH)

    print("\nModel parameters in use:")
    for k, v in params.items():
        print(f"  {k} = {v}")

    results = []
    for region_name, region_cfg in regions.items():
        print(f"\nBuilding composite CSI for region: {region_name}")
        composite_csi = compute_region_composite_csi(region_name, region_cfg, params)

        if region_name not in yields_df.columns:
            print(f"  ! No yield column found for '{region_name}' in the Yields sheet — skipping.")
            continue

        result = analyze_region(region_name, composite_csi, yields_df[region_name], params["Z_THRESHOLD"])
        results.append(result)

    summary = pd.DataFrame(results)
    print("\n" + "=" * 90)
    print("                 MULTI-REGION CSI vs YIELD — DIRECTIONAL SIGNAL REPORT")
    print("=" * 90)
    print(summary.to_string(index=False))
    print("=" * 90)
    print("\nCSI_R2 = how much of the DETRENDED yield variance the CSI signal explains in-sample.")
    print("Low CSI_R2 (< ~0.15) means the Signal for that region is built on a weak/noisy")
    print("relationship — treat OVERWEIGHT/UNDERWEIGHT calls there with real caution, since")
    print("the heat/drought/disease weighting was originally calibrated on Eastern, not this region.")
    weak = summary[summary["CSI_R2"] < 0.15] if "CSI_R2" in summary.columns else pd.DataFrame()
    if len(weak) > 0:
        print(f"\nWeak-signal regions this run: {', '.join(weak['Region'].tolist())}")