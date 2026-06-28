import numpy as np
import pandas as pd
import openmeteo_requests
import requests_cache
import time
from retry_requests import retry
from scipy import stats
from scipy.optimize import curve_fit

# ---------------------------------------------------------------------------
# 0. EXCEL WORKBOOK — single source of truth for all config + data
#    Expected sheets:
#      Locations    -> Region, Location_Name, Latitude, Longitude, Weight
#      Yields       -> Year, <one column per Region>
#      Model_Params -> Region, HEAT_THRESHOLD, ALPHA_DROUGHT, RAMULARIA_LAG, Z_THRESHOLD
#                       (one row per Region; a row of (0,0,0) on the first
#                       three columns is treated as "uncalibrated" and falls
#                       back to the fallback_region's values)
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
def load_model_params(excel_path, fallback_region="Eastern"):
    """Model_Params sheet (per-region grid):
        Region, HEAT_THRESHOLD, ALPHA_DROUGHT, RAMULARIA_LAG, Z_THRESHOLD
    -> {Region: {"HEAT_THRESHOLD": ..., "ALPHA_DROUGHT": ..., "RAMULARIA_LAG": ..., "Z_THRESHOLD": ...}}

    Tolerant of the 'Reigon' column typo and the 'Z_THRESHOL' column typo.

    A row where HEAT_THRESHOLD / ALPHA_DROUGHT / RAMULARIA_LAG are all 0 is
    treated as "not yet calibrated" (these are physically nonsensical at 0 —
    e.g. ALPHA_DROUGHT=0 zeroes the entire drought term, HEAT_THRESHOLD=0
    means any temp above freezing counts as heat stress) rather than a real
    value, and falls back to fallback_region's row with a warning. This
    stops half-filled calibration rows from silently producing garbage CSI.
    """
    df = pd.read_excel(excel_path, sheet_name="Model_Params")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={"Reigon": "Region", "Z_THRESHOL": "Z_THRESHOLD"})

    required = ["Region", "HEAT_THRESHOLD", "ALPHA_DROUGHT", "RAMULARIA_LAG", "Z_THRESHOLD"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Model_Params sheet is missing column(s) {missing}. Found: {list(df.columns)}")

    rows = {str(r.Region).strip(): r for r in df.itertuples(index=False)}
    if fallback_region not in rows:
        raise ValueError(f"fallback_region '{fallback_region}' not found in Model_Params. Available: {list(rows)}")

    fallback_row = rows[fallback_region]
    region_params = {}
    for region, row in rows.items():
        uncalibrated = (row.HEAT_THRESHOLD == 0 and row.ALPHA_DROUGHT == 0 and row.RAMULARIA_LAG == 0)
        source_row = fallback_row if uncalibrated else row

        if uncalibrated and region != fallback_region:
            print(f"  ! '{region}' has placeholder (0,0,0) stress params — not yet calibrated. "
                  f"Falling back to '{fallback_region}' values until you run the calibration script.")

        region_params[region] = {
            "HEAT_THRESHOLD": float(source_row.HEAT_THRESHOLD),
            "ALPHA_DROUGHT": float(source_row.ALPHA_DROUGHT),
            "RAMULARIA_LAG": int(source_row.RAMULARIA_LAG),
            "Z_THRESHOLD": float(row.Z_THRESHOLD),  # Z_THRESHOLD is never a placeholder-0 case
        }

    return region_params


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
        "ET0": np.nan_to_num(response.Variables(2).ValuesAsNumpy(), nan=2.0),
    })
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    return df[df["Month"].isin(GROWING_MONTHS)].sort_values("Date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. PER-LOCATION ANNUAL CSI SERIES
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
# 5. COMPOSITE CSI FOR ONE REGION
# ---------------------------------------------------------------------------
def compute_region_composite_csi(region_name, region_cfg, params):
    per_location_series = {}

    for loc_name, coords in region_cfg["locations"].items():
        print(f"  [{region_name}] syncing {loc_name}...")
        hist_df = fetch_location_history(coords["lat"], coords["lon"])
        per_location_series[loc_name] = compute_annual_csi_series(hist_df, params)
        time.sleep(2)

    csi_df = pd.DataFrame(per_location_series)
    weights = region_cfg["spatial_weights"]
    csi_df["Composite_CSI"] = sum(csi_df[loc] * weights[loc] for loc in weights)
    return csi_df["Composite_CSI"]


# ---------------------------------------------------------------------------
# 6. LR LINE FIT + PREDICTION
# ---------------------------------------------------------------------------
def fit_csi_yield_line(composite_csi_series, region_yields):
    merged = pd.DataFrame({"CSI": composite_csi_series, "Yield": region_yields}).dropna()
    if len(merged) < 5:
        return {"Error": "Not enough overlapping CSI/yield years to fit a line"}

    years_sorted = sorted(merged.index)
    holdout_year = years_sorted[-1]
    train_years = years_sorted[:-1]

    train = merged.loc[train_years]
    test = merged.loc[[holdout_year]]

    trend_slope, trend_intercept = np.polyfit(train.index.values, train["Yield"].values, 1)
    train_detrend = train["Yield"].values - (trend_slope * train.index.values + trend_intercept)

    beta, alpha = np.polyfit(train["CSI"].values, train_detrend, 1)

    fitted_train = trend_slope * train.index.values + trend_intercept + (alpha + beta * train["CSI"].values)
    residual_std = np.std(train["Yield"].values - fitted_train)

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
    trend = line_fit["trend_slope"] * year + line_fit["trend_intercept"]
    shock = line_fit["alpha"] + line_fit["beta"] * csi_value
    return trend + shock


# ---------------------------------------------------------------------------
# 6b. NON-LINEARITY DIAGNOSTIC (NEW)
#     Linear vs quadratic (with F-test) vs Mitscherlich saturation curve,
#     all fit on the same Year-detrended target fit_csi_yield_line() uses.
# ---------------------------------------------------------------------------
def mitscherlich(csi, y_max, k, csi0):
    """Diminishing-returns response: shock size rises with CSI then flattens."""
    return y_max * (1 - np.exp(-k * (csi - csi0)))


def test_csi_nonlinearity(composite_csi_series, region_yields, region_name="region"):
    merged = pd.DataFrame({"CSI": composite_csi_series, "Yield": region_yields}).dropna()
    n = len(merged)
    if n < 8:
        return {"Error": f"Only {n} overlapping years — too few to test curvature reliably (need 8+)."}

    years = merged.index.values.astype(float)
    csi = merged["CSI"].values
    yld = merged["Yield"].values

    trend_slope, trend_intercept = np.polyfit(years, yld, 1)
    detrend = yld - (trend_slope * years + trend_intercept)

    # Model 1: linear
    beta1, alpha1 = np.polyfit(csi, detrend, 1)
    fitted1 = alpha1 + beta1 * csi
    ss_res1 = np.sum((detrend - fitted1) ** 2)
    ss_tot = np.sum((detrend - detrend.mean()) ** 2)
    r2_linear = 1 - ss_res1 / ss_tot if ss_tot > 0 else np.nan

    # Model 2: quadratic
    coefs2 = np.polyfit(csi, detrend, 2)
    fitted2 = np.polyval(coefs2, csi)
    ss_res2 = np.sum((detrend - fitted2) ** 2)
    r2_quad = 1 - ss_res2 / ss_tot if ss_tot > 0 else np.nan

    # F-test: does quadratic earn its extra parameter?
    df1 = 1
    df2 = n - 3
    if df2 > 0 and ss_res2 > 0:
        f_stat = ((ss_res1 - ss_res2) / df1) / (ss_res2 / df2)
        p_value = stats.f.sf(f_stat, df1, df2)
    else:
        f_stat, p_value = np.nan, np.nan

    # Model 3: Mitscherlich saturation curve
    r2_sat = np.nan
    sat_params = None
    try:
        p0 = [detrend.max() - detrend.min(), 0.1, csi.min()]
        sat_params, _ = curve_fit(mitscherlich, csi, detrend, p0=p0, maxfev=5000)
        fitted3 = mitscherlich(csi, *sat_params)
        ss_res3 = np.sum((detrend - fitted3) ** 2)
        r2_sat = 1 - ss_res3 / ss_tot if ss_tot > 0 else np.nan
    except RuntimeError:
        pass

    print(f"\n--- CSI non-linearity test: {region_name} (n={n} years) ---")
    print(f"  Linear      R^2 = {r2_linear:.3f}")
    print(f"  Quadratic   R^2 = {r2_quad:.3f}   (F={f_stat:.2f}, p={p_value:.3f})")
    if sat_params is not None:
        print(f"  Saturation  R^2 = {r2_sat:.3f}   (y_max={sat_params[0]:.3f}, k={sat_params[1]:.3f}, csi0={sat_params[2]:.3f})")
    else:
        print("  Saturation curve did not converge.")

    if not np.isnan(p_value) and p_value < 0.05:
        print(f"  -> Quadratic term IS significant (p={p_value:.3f}). Curvature looks real.")
    else:
        print(f"  -> Quadratic term NOT significant. Could be truly linear, or just underpowered.")

    return {
        "n_years": n, "r2_linear": r2_linear, "r2_quadratic": r2_quad,
        "f_stat": f_stat, "p_value": p_value, "r2_saturation": r2_sat,
        "saturation_params": sat_params,
    }


# ---------------------------------------------------------------------------
# 6c. SERIAL CORRELATION DIAGNOSTIC (NEW)
#     Checks whether CSI has real year-to-year persistence (drought years
#     clustering) before deciding between i.i.d. resampling, AR(1)/block
#     bootstrap, or a discrete Markov chain for the Monte Carlo.
# ---------------------------------------------------------------------------
def test_csi_autocorrelation(composite_csi_series, region_name="region"):
    """
    Lag-1 autocorrelation of the composite CSI series, plus a quick
    significance check against the n-dependent threshold for "is this
    likely real, not noise" (~1.96/sqrt(n) for a white-noise series).

    Returns the autocorr value and a plain-language recommendation for
    which Monte Carlo approach fits what was found.
    """
    series = composite_csi_series.dropna().sort_index()
    n = len(series)
    if n < 8:
        return {"Error": f"Only {n} years — too few to assess autocorrelation reliably."}

    rho1 = series.autocorr(lag=1)
    # Approximate 95% significance band for autocorrelation of a white-noise
    # series of length n (standard large-sample approximation: +/- 1.96/sqrt(n))
    sig_band = 1.96 / np.sqrt(n)

    print(f"\n--- CSI serial correlation: {region_name} (n={n} years) ---")
    print(f"  Lag-1 autocorrelation = {rho1:.3f}   (95% noise band: +/-{sig_band:.3f})")

    if abs(rho1) < sig_band:
        verdict = "NONE"
        print("  -> No meaningful persistence detected. Years behave roughly independently.")
        print("     Plain i.i.d. resampling in the Monte Carlo is fine as-is — a Markov chain")
        print("     or AR(1) would just be fitting structure to noise here.")
    elif rho1 > 0:
        verdict = "POSITIVE"
        print("  -> Real positive persistence: stress years tend to cluster (e.g. multi-year")
        print("     drought runs). i.i.d. resampling will UNDERSTATE tail risk. Worth adding")
        print("     AR(1) or a block bootstrap (2-3 year blocks) to the Monte Carlo.")
    else:
        verdict = "NEGATIVE"
        print("  -> Real negative persistence: stress years tend to alternate/mean-revert.")
        print("     Less common agronomically — worth double-checking this isn't an artifact")
        print("     of how the composite is built before acting on it.")

    return {"n_years": n, "lag1_autocorr": rho1, "significance_band": sig_band, "verdict": verdict}


# ---------------------------------------------------------------------------
# 7. PER-REGION PREDICTION & TRADE SIGNAL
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
# ---------------------------------------------------------------------------
def get_region_regression(region_name, excel_path=EXCEL_PATH):
    all_params = load_model_params(excel_path)
    regions = load_region_config(excel_path)
    yields_df = load_regional_yields(excel_path)

    if region_name not in regions:
        raise ValueError(f"'{region_name}' not found in Locations sheet. Available: {list(regions)}")
    if region_name not in yields_df.columns:
        raise ValueError(f"'{region_name}' not found in Yields sheet. Available: {list(yields_df.columns)}")
    if region_name not in all_params:
        raise ValueError(f"'{region_name}' not found in Model_Params sheet. Available: {list(all_params)}")

    region_params = all_params[region_name]
    composite_csi = compute_region_composite_csi(region_name, regions[region_name], region_params)
    return fit_csi_yield_line(composite_csi, yields_df[region_name])


# ---------------------------------------------------------------------------
# 9. MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Loading config and data from {EXCEL_PATH} ...")
    all_params = load_model_params(EXCEL_PATH)
    regions = load_region_config(EXCEL_PATH)
    yields_df = load_regional_yields(EXCEL_PATH)

    print("\nModel parameters in use (per region):")
    params_table = pd.DataFrame(all_params).T
    print(params_table.to_string())

    results = []
    autocorr_results = []
    for region_name, region_cfg in regions.items():
        if region_name not in all_params:
            print(f"\n! No Model_Params row for '{region_name}' — skipping.")
            continue
        region_params = all_params[region_name]

        print(f"\nBuilding composite CSI for region: {region_name}")
        composite_csi = compute_region_composite_csi(region_name, region_cfg, region_params)

        if region_name not in yields_df.columns:
            print(f"  ! No yield column found for '{region_name}' in the Yields sheet — skipping.")
            continue

        # NEW: run the non-linearity diagnostic before the regression call
        test_csi_nonlinearity(composite_csi, yields_df[region_name], region_name)

        # NEW: check serial correlation -> informs Monte Carlo design choice
        autocorr_results.append({
            "Region": region_name,
            **test_csi_autocorrelation(composite_csi, region_name)
        })

        result = analyze_region(region_name, composite_csi, yields_df[region_name], region_params["Z_THRESHOLD"])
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

    print("\n" + "=" * 90)
    print("                 CSI SERIAL CORRELATION — MONTE CARLO DESIGN GUIDANCE")
    print("=" * 90)
    autocorr_summary = pd.DataFrame(autocorr_results)
    print(autocorr_summary.to_string(index=False))
    print("=" * 90)
    positive = autocorr_summary[autocorr_summary.get("verdict", pd.Series(dtype=str)) == "POSITIVE"] if len(autocorr_summary) else pd.DataFrame()
    if len(positive) > 0:
        print(f"\nRegions with real positive persistence: {', '.join(positive['Region'].tolist())}")
        print("-> For these, use AR(1) or block-bootstrap resampling in the Monte Carlo, not i.i.d.")
    else:
        print("\nNo region showed significant persistence — i.i.d. resampling is fine everywhere.")
        print("A discrete Markov chain would not be adding real structure here.")