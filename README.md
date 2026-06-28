# Multi-Reigon_Barley_Spatial_Arbitrage_Signal
A geospatial statistical engine designed to identify spatial arbitrage opportunities in agricultural commodities by modeling localized environmental stress and predicting crop yield anomalies across macro trading regions.

The system automates the complete data pipeline: it ingests physical location parameters from an Excel runtime configuration, syncs historical weather anomalies via the Open-Meteo API, aggregates a weighted regional Crop Stress Index (CSI), and extracts an actionable trading signal based on a Signal-to-Noise Ratio (SNR) threshold.

## System Architeture & Data Flow
[ Excel Workbook Configuration ] 
 (Locations, Yields, Model Params)
               │
               ▼
   [ Open-Meteo Archive API ] ──(Cached Ingestion)──► [ Per-Location Daily Data ]
                                                                   │
                                                                   ▼
  [ Signal Generation Report ] ◄──(Detrended Line Fit)◄── [ Composite Regional CSI ]
               │
               ▼
     [ Advanced Diagnostics ] ──► 1. Non-Linearity (F-Test / Mitscherlich Saturation)
                                  2. Serial Correlation (Lag-1 Autoregression Guide)
## Workbook Configs
1. Location - Maps specfic coordiante nodes to reigons and defines spaitial weifhts for the regional composition
2. Yields - Stores historical crop yield metrics from (https://www.gov.uk/government/statistics/cereal-and-oilseed-rape-production/cereal-and-oilseed-production-in-the-united-kingdom-2025)
3. Model_Params - Stores physical stress thresholds and risk limits per region

# Maths is written in the PDF attached
