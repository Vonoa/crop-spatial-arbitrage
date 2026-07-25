import numpy as np
import pandas as pd
import openmeteo_requests
import requests_cache
from retry_requests import retry

# ---------------------------------------------------------------------------
# 1. LIVE TRADING DESK INITIALIZATION & SETTINGS
# ---------------------------------------------------------------------------
cache_session = requests_cache.CachedSession('weather_sim_cache', expire_after=-1)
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

# Empirical Regression Machine Parameters (Trained via 1_historical_backtester.py)
BETA = -0.000412  
ALPHA = 0.0514
TREND_SLOPE = 0.0241
TREND_INTERCEPT = -42.82

# Biological Engine Constants
HEAT_THRESHOLD = 18.0   
ALPHA_DROUGHT = 0.012   
RAMULARIA_LAG = 7       
TOTAL_SEASON_DAYS = 184 # March 1 to August 31 (Leap years handled dynamically)

def continuous_vulnerability(progress):
    return 6.0 * (progress ** 1.8) * ((1.0 - progress) ** 0.8)

def continuous_pathogen_gamma(progress):
    return 5.2 * (progress ** 1.2) * ((1.0 - progress) ** 1.1)

# ---------------------------------------------------------------------------
# 2. STEP A: GENERATE HISTORICAL BASELINE LOOKBACK MATRIX (2006-2024)
# ---------------------------------------------------------------------------
def fetch_clean_historical_archive():
    """
    Downloads and prepares full-season historical data matrices from 2006 to 2024
    to serve as the Monte Carlo stochastic paths for the summer blind spot.
    """
    archive_url = "https://archive-api.open-meteo.com/v1/archive"
    master_historical_db = {loc: {} for loc in locations.keys()}
    
    for loc_name, coords in locations.items():
        params = {
            "latitude": coords["lat"], "longitude": coords["lon"],
            "start_date": "2006-03-01", "end_date": "2024-08-31",
            "daily": ["temperature_2m_mean", "precipitation_sum", "et0_fao_evapotranspiration"],
            "timezone": "GMT"
        }
        response = openmeteo.weather_api(archive_url, params)[0].Daily()
        
        dates = pd.date_range(
            start=pd.to_datetime(response.Time(), unit="s", utc=True),
            periods=len(response.Variables(0).ValuesAsNumpy()), 
            freq='D'
        )
        
        df = pd.DataFrame({
            "Date": dates,
            "Temperature": response.Variables(0).ValuesAsNumpy(),
            "Precipitation": response.Variables(1).ValuesAsNumpy(),
            "ET0": np.nan_to_num(response.Variables(2).ValuesAsNumpy(), nan=2.0)
        })
        df["Year"] = df["Date"].dt.year
        df["Month"] = df["Date"].dt.month
        df["Day"] = df["Date"].dt.day
        # Filter strictly for growing season windows
        df = df[df["Month"].isin([3,4,5,6,7,8])].copy()
        
        for year, group in df.groupby("Year"):
            if len(group) >= 150:
                master_historical_db[loc_name][year] = group.sort_values("Date").reset_index(drop=True)
                
    return master_historical_db

# ---------------------------------------------------------------------------
# 3. STEP B: INGEST LIVE DETERMINISTIC DATA STRINGS (MARCH 1 -> JUNE 24, 2025)
# ---------------------------------------------------------------------------
def fetch_live_2025_deterministic_timeline(cutoff_date="2025-05-24"):
    """
    Fuses real-world 2025 actuals up to the execution day with your 30-day forecast.
    Note: Open-Meteo Archive API serves real data up to the current week.
    """
    archive_url = "https://archive-api.open-meteo.com/v1/archive"
    deterministic_db = {}
    
    # Calculate forecast boundary
    end_forecast = pd.to_datetime(cutoff_date) + pd.Timedelta(days=30)
    end_forecast_str = end_forecast.strftime("%Y-%m-%d")
    
    for loc_name, coords in locations.items():
        params = {
            "latitude": coords["lat"], "longitude": coords["lon"],
            "start_date": "2025-03-01",
            "end_date": end_forecast_str, # Fusing actuals + forecast period
            "daily": ["temperature_2m_mean", "precipitation_sum", "et0_fao_evapotranspiration"],
            "timezone": "GMT"
        }
        response = openmeteo.weather_api(archive_url, params)[0].Daily()
        dates = pd.date_range(
            start=pd.to_datetime(response.Time(), unit="s", utc=True),
            periods=len(response.Variables(0).ValuesAsNumpy()), freq='D'
        )
        df = pd.DataFrame({
            "Date": dates,
            "Temperature": response.Variables(0).ValuesAsNumpy(),
            "Precipitation": response.Variables(1).ValuesAsNumpy(),
            "ET0": np.nan_to_num(response.Variables(2).ValuesAsNumpy(), nan=2.0)
        }).sort_values("Date").reset_index(drop=True)
        
        deterministic_db[loc_name] = df
        
    return deterministic_db

# ---------------------------------------------------------------------------
# 4. STEP C: PROBABILISTIC FORWARD SIMULATION LOOP ENGINE
# ---------------------------------------------------------------------------
def run_midseason_monte_carlo(deterministic_2025, historical_archive, cutoff_date_str="2025-05-24"):
    sim_years = list(historical_archive["East_Anglia"].keys())
    pathway_records = []
    
    # Define timeline splits
    forecast_cutoff_day = pd.to_datetime(cutoff_date_str) + pd.Timedelta(days=30)
    split_mm_dd = forecast_cutoff_day.strftime("%m-%d") # e.g., "06-23"
    
    print(f"\nTerminal Forecast Date: {forecast_cutoff_day.strftime('%Y-%m-%d')}. Running Block Resampling Matrix...")

    # Loop over every historical potential path
    for sim_year in sim_years:
        path_csi_results = {}
        
        for loc in locations.keys():
            # 1. Isolate Deterministic Segment [March 1 to June 23]
            det_df = deterministic_2025[loc].copy()
            
            # 2. Isolate Stochastic Blind Spot Segment [June 24 to August 31] from historical archives
            hist_df = historical_archive[loc][sim_year]
            stoch_df = hist_df[hist_df["Date"].dt.strftime("%m-%d") > split_mm_dd].copy()
            
            # Fuse the streams seamlessly
            fused_season = pd.concat([det_df, stoch_df]).reset_index(drop=True)
            total_days = len(fused_season)
            
            # 3. Process Ramularia Spore Interaction Anomalies across the fused sequence
            temp_vals = fused_season["Temperature"].values
            rain_vals = fused_season["Precipitation"].values
            t_anom = np.maximum(0.0, temp_vals - temp_vals.mean())
            r_anom = np.maximum(0.0, rain_vals - rain_vals.mean())
            ram_interaction = np.zeros(total_days)
            
            k = RAMULARIA_LAG
            for d in range(total_days):
                stress_start = max(0, d - k)
                release_end = min(total_days, d + k)
                stress_window = t_anom[stress_start:d] if d > stress_start else np.array([0.0])
                release_window = r_anom[d:release_end] if release_end > d else np.array([0.0])
                ram_interaction[d] = np.mean(stress_window) * np.mean(release_window)
            
            # 4. Integrate State Updates through the Cumulative Vulnerability Pipeline
            cwd_state = 0.0
            accumulated_annual_csi = 0.0
            
            for idx, row in enumerate(fused_season.itertuples()):
                progress = idx / (total_days - 1)
                v_t = continuous_vulnerability(progress)
                gamma_t = continuous_pathogen_gamma(progress)
                
                # Update continuous state-retaining tracker
                cwd_state = max(0.0, cwd_state + row.ET0 - row.Precipitation)
                
                # Daily degradation stress components
                s_heat = (max(0.0, row.Temperature - HEAT_THRESHOLD) ** 1.3) * v_t
                s_drought = (np.exp(ALPHA_DROUGHT * cwd_state) - 1.0) * v_t
                s_ram = ram_interaction[idx] * gamma_t * v_t
                
                daily_total = (s_heat * 0.25) + (s_drought * 0.55) + (s_ram * 0.20)
                accumulated_annual_csi += daily_total
                
            path_csi_results[loc] = accumulated_annual_csi
            
        # Calculate dynamic production-weighted composite value for this specific state of nature
        path_composite_csi = sum(path_csi_results[l] * spatial_weights[l] for l in locations.keys())
        
        # Structure record row
        rec = {"Simulated_Path_Year": sim_year, "Composite_CSI": path_composite_csi}
        for l in locations.keys():
            rec[f"CSI_{l}"] = path_csi_results[l]
        pathway_records.append(rec)
        
    return pd.DataFrame(pathway_records)
# ---------------------------------------------------------------------------
# 5. DIRECTIONAL PORTFOLIO EXECUTOR (REPLACING SPATIAL ARBITRAGE)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Initializing Live Desk Data Retrieval Matrices...")
    historical_db = fetch_clean_historical_archive()
    deterministic_2025 = fetch_live_2025_deterministic_timeline(cutoff_date="2025-05-24")
    
    # Run forward simulation pass
    sim_results = run_midseason_monte_carlo(deterministic_2025, historical_db, cutoff_date_str="2025-05-24")
    
    # Map Composite CSI to total portfolio detrended yield shocks 
    sim_results["Shock_Composite"] = (BETA * sim_results["Composite_CSI"]) + ALPHA
    
    # Calculate full nominal yield paths
    pred_trend_2025 = (TREND_SLOPE * 2025.0) + TREND_INTERCEPT
    sim_results["Final_Predicted_Yield"] = pred_trend_2025 + sim_results["Shock_Composite"]

    # --- PORTFOLIO SYSTEMATIC METRICS ---
    expected_yield_2025 = sim_results['Final_Predicted_Yield'].mean()
    yield_variance = sim_results['Final_Predicted_Yield'].std()
    
    # Calculate the Directional Signal-to-Noise Ratio relative to baseline trend
    # (How many standard deviations is our mid-season projection away from a normal year?)
    directional_signal_to_noise = (expected_yield_2025 - pred_trend_2025) / yield_variance

    print("\n" + "="*60)
    print("         COMMODITY DIRECTIONAL PORTFOLIO SIGNAL REPORT        ")
    print("="*60)
    print(f"2025 Baseline Structural Trend:      {pred_trend_2025:.3f} t/ha")
    print(f"Simulated Mean Portfolio Yield:      {expected_yield_2025:.3f} t/ha")
    print(f"Expected Net Yield Deviation (Shock): {sim_results['Shock_Composite'].mean():+.3f} t/ha")
    print(f"Pathway Tracking Volatility (Noise):  {yield_variance:.3f}")
    print(f"Portfolio Signal-to-Noise Ratio:     {directional_signal_to_noise:+.2f}")
    print("-"*60)
    
    # --- AUTOMATED DIRECTIONAL POSITIONING MATRIX ---
    # Trigger bounds: +/- 0.75 Signal-to-Noise hurdle to shift from a Neutral baseline
    Z_THRESHOLD = 0.75 
    
    print("PORTFOLIO ALLOCATION SPECIFICATION:")
    if directional_signal_to_noise < -Z_THRESHOLD:
        print("➔ OVERALL REGIONAL ALLOCATION: UNDERWEIGHT")
        print(f"  Reasoning: Accumulated biological stress inputs point to structural crop degradation")
        print(f"             clear of late-summer climate noise bounds.")
        
    elif directional_signal_to_noise > Z_THRESHOLD:
        print("➔ OVERALL REGIONAL ALLOCATION: OVERWEIGHT")
        print(f"  Reasoning: Optimal early-season moisture retaining states and minimal thermal anomalies")
        print(f"             indicate statistically robust structural outperformance.")
        
    else:
        print("➔ OVERALL REGIONAL ALLOCATION: NEUTRAL")
        print(f"  Reasoning: Expected yield remains well within standard baseline historical variances.")
        print(f"             Stochastic late-summer climate volatility dominates the signal bounds.")
    print("="*60 + "\n")