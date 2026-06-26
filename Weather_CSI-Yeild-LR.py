import openmeteo_requests
import requests_cache
from retry_requests import retry
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. INITIALIZATION, LOCATION SETUP & PRODUCTION-WEIGHTED SPATIAL POOLING
# ---------------------------------------------------------------------------
cache_session = requests_cache.CachedSession('weather_cache', expire_after=-1)
retry_session = retry(cache_session, retries=2, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

locations = {
    "East_Anglia": {"lat": 52.50, "lon": 1.00},
    "SaffromWalden": {"lat": 52.03, "lon": 0.25},
    "Stownmarket": {"lat": 52.16, "lon": 0.99},
    "Fakeham": {"lat": 52.83, "lon": 0.848}
}

spatial_weights = {
    "Fakeham": 0.40,       
    "Stownmarket": 0.35,   
    "SaffromWalden": 0.15, 
    "East_Anglia": 0.10    
}

historical_url = "https://archive-api.open-meteo.com/v1/archive"
growing_months = [3, 4, 5, 6, 7, 8]
month_labels = ["Mar", "Apr", "May", "Jun", "Jul", "Aug"]

# --- BIO-METEOROLOGICAL MODEL PARAMETERS ---
GDD_BASE = 5.0          
HEAT_THRESHOLD = 18.0   
ALPHA_DROUGHT = 0.012   
RAMULARIA_LAG = 7       

def continuous_vulnerability(progress):
    return 6.0 * (progress ** 1.8) * ((1.0 - progress) ** 0.8)

def continuous_pathogen_gamma(progress):
    return 5.2 * (progress ** 1.2) * ((1.0 - progress) ** 1.1)

# ---------------------------------------------------------------------------
# 2. DATA PROCESSING & RISK FEED GENERATION LOOP
# ---------------------------------------------------------------------------
location_csi_series = {}
regional_heatmap_data = {loc: {} for loc in locations.keys()}
master_records = []
east_anglia_hist_df = None

for loc_name, coords in locations.items():
    print(f"Syncing daily spatial data streams for: {loc_name}...")
    
    historical_params = {
        "latitude": coords["lat"],
        "longitude": coords["lon"],
        "start_date": "2006-03-01",
        "end_date": "2025-08-31",
        "daily": ["temperature_2m_mean", "precipitation_sum", "et0_fao_evapotranspiration"],
        "timezone": "GMT"
    }

    historical_response = openmeteo.weather_api(historical_url, historical_params)
    hist_response = historical_response[0]
    hist_daily = hist_response.Daily()

    start_date = pd.to_datetime(hist_daily.Time(), unit="s", utc=True)
    hist_dates = pd.date_range(
        start=start_date, periods=len(hist_daily.Variables(0).ValuesAsNumpy()), 
        freq=pd.Timedelta(seconds=hist_daily.Interval())
    )

    loc_hist_df = pd.DataFrame({
        "Date": hist_dates,
        "Temperature": hist_daily.Variables(0).ValuesAsNumpy(),
        "Precipitation": hist_daily.Variables(1).ValuesAsNumpy(),
        "ET0": np.nan_to_num(hist_daily.Variables(2).ValuesAsNumpy(), nan=2.0)
    })
    
    loc_hist_df["Year"] = loc_hist_df["Date"].dt.year
    loc_hist_df["Month"] = loc_hist_df["Date"].dt.month
    loc_hist_df["Day"] = loc_hist_df["Date"].dt.day
    loc_hist_df = loc_hist_df[loc_hist_df["Month"].isin(growing_months)].sort_values(["Year", "Date"])
    
    if loc_name == "East_Anglia":
        east_anglia_hist_df = loc_hist_df.copy()

    years = sorted(loc_hist_df["Year"].unique())
    loc_records = []

    for year in years:
        year_data = loc_hist_df[loc_hist_df["Year"] == year].copy()
        total_days = len(year_data)
        if total_days < 150: continue
            
        temp_vals = year_data["Temperature"].values
        rain_vals = year_data["Precipitation"].values
        t_anom = np.maximum(0.0, temp_vals - temp_vals.mean())
        r_anom = np.maximum(0.0, rain_vals - rain_vals.mean())
        
        ram_interaction_series = np.zeros(total_days)
        k = RAMULARIA_LAG
        for d in range(total_days):
            stress_start = max(0, d - k)
            release_end = min(total_days, d + k)
            stress_window = t_anom[stress_start:d] if d > stress_start else np.array([0.0])
            release_window = r_anom[d:release_end] if release_end > d else np.array([0.0])
            ram_interaction_series[d] = np.mean(stress_window) * np.mean(release_window)

        cwd = 0.0
        monthly_breakdown = {m: {"heat": 0.0, "drought": 0.0, "ramularia": 0.0, "total": 0.0} for m in growing_months}

        for idx, row in enumerate(year_data.itertuples()):
            progress = idx / (total_days - 1)
            v_t = continuous_vulnerability(progress)
            
            daily_heat_stress = (max(0.0, row.Temperature - HEAT_THRESHOLD) ** 1.3) * v_t
            cwd = max(0.0, cwd + row.ET0 - row.Precipitation)
            daily_drought_stress = (np.exp(ALPHA_DROUGHT * cwd) - 1.0) * v_t
            
            gamma_t = continuous_pathogen_gamma(progress)
            daily_ram_stress = ram_interaction_series[idx] * gamma_t * v_t
            
            daily_total = (daily_heat_stress * 0.25) + (daily_drought_stress * 0.55) + (daily_ram_stress * 0.20)
            
            m = row.Month
            monthly_breakdown[m]["heat"] += daily_heat_stress / 30.0
            monthly_breakdown[m]["drought"] += daily_drought_stress / 30.0
            monthly_breakdown[m]["ramularia"] += daily_ram_stress / 30.0
            monthly_breakdown[m]["total"] += daily_total

        for m in growing_months:
            rec = {
                "Location": loc_name, "Year": year, "Month": m,
                "Weighted_S_Temp": monthly_breakdown[m]["heat"] * 0.25,
                "Weighted_S_Rain": monthly_breakdown[m]["drought"] * 0.55,
                "Ramularia_Weighted": monthly_breakdown[m]["ramularia"],
                "Weighted_Monthly_Stress": monthly_breakdown[m]["total"]
            }
            loc_records.append(rec)
            master_records.append(rec)

    loc_matrix_df = pd.DataFrame(loc_records)
    annual_stress = loc_matrix_df.groupby("Year")["Weighted_Monthly_Stress"].sum()
    location_csi_series[loc_name] = annual_stress
    
    for y, val in annual_stress.items():
        regional_heatmap_data[loc_name][y] = val

csi_combined_df = pd.DataFrame(location_csi_series)
csi_combined_df["Composite_CSI"] = sum(csi_combined_df[loc] * spatial_weights[loc] for loc in locations.keys())

# ---------------------------------------------------------------------------
# 3. EMPIRICAL REGRESSION MACHINE (TRAIN <= 2024, TEST == 2025)
# ---------------------------------------------------------------------------
yields = {
    2006: 5.473, 2007: 5.204, 2008: 5.917, 2009: 5.632, 2010: 4.885,
    2011: 4.167, 2012: 5.674, 2013: 5.816, 2014: 6.312, 2015: 6.227,
    2016: 5.597, 2017: 5.719, 2018: 5.335, 2019: 6.333, 2020: 5.484,
    2021: 5.544, 2022: 5.786, 2023: 5.635, 2024: 5.929, 2025: 5.023,
}
yield_df = pd.DataFrame(list(yields.items()), columns=["Year", "Yield"]).set_index("Year")
master_df = pd.merge(csi_combined_df, yield_df, left_index=True, right_index=True)

train_df = master_df.loc[2006:2024].copy()
test_df = master_df.loc[[2025]].copy()

# Fit trend and sensitivity exclusively on training split
trend_slope, trend_intercept = np.polyfit(train_df.index.values, train_df["Yield"].values, 1)
train_df["Yield_Trend"] = trend_slope * train_df.index.values + trend_intercept
train_df["Yield_Detrend"] = train_df["Yield"] - train_df["Yield_Trend"]

beta, alpha = np.polyfit(train_df["Composite_CSI"].values, train_df["Yield_Detrend"].values, 1)
r_squared_train = 1 - (np.sum((train_df["Yield_Detrend"].values - (alpha + beta * train_df["Composite_CSI"].values)) ** 2) / 
                       np.sum((train_df["Yield_Detrend"].values - train_df["Yield_Detrend"].mean()) ** 2))

# Forward pass on 2025 Out-of-Sample verification data
pred_trend_2025 = trend_slope * 2025.0 + trend_intercept
pred_detrend_2025 = alpha + beta * test_df.loc[2025, "Composite_CSI"]
predicted_yield_2025 = pred_trend_2025 + pred_detrend_2025
actual_yield_2025 = test_df.loc[2025, "Yield"]

master_df["Yield_Trend"] = trend_slope * master_df.index.values + trend_intercept
master_df["Predicted_Yield"] = master_df["Yield_Trend"] + (alpha + beta * master_df["Composite_CSI"])
