## Research & Evolution

### Original Research Question
> Can regional crop yield deviations be predicted from environmental conditions early enough in the growing season to capture directional spatial arbitrage signals before the broader market prices them in?

### Phase 1: Hand-Engineered CSI Score Baseline
The initial engine utilized a deterministic, hand-engineered **Crop Stress Index (CSI)** linear baseline. Daily weather data (March 1 – August 31; 184 days per growing season) was fed into a parameter-driven stress function targeting three core environmental risks:
1. **Heat Stress:** Threshold-based degree-day accumulation.
2. **Drought Stress:** Calculated via a localized Precipitation to Evapotranspiration ($P-ET_0$) moisture balance index.
3. **Disease Risk (*Ramularia*):** Modeled using rolling multi-day humidity and shortwave solar radiation thresholds with customized biological lags.

##### System Architecture & Data Flow
<img width="1335" height="1820" alt="Flowchart (2)" src="https://github.com/user-attachments/assets/a19fb853-fef2-4d50-b142-aaabf2606a29" />

#### Why It Fails In Production
While mathematically sound, calibrating this model natively across multiple geographic zones revealed high structural noise. When extending the model back to historical baselines (dating back to **1999**), regional regressions yielded low $CSI\_R^2$ values ($< 0.15$) across uncalibrated secondary regions. This proved that a singular, fixed, hand-engineered relationship calibrated on a primary region fails to capture localized non-linear weather sensitivities elsewhere, generating unreliable cross-regional arbitrage signals.

## Phase 2: Machine Learning Framework
To test if data-driven architectures could overcome the limitations of the hand-engineered index, the framework was refactored to learn the latent crop stress function directly from multivariate weather inputs.

### The Small Dataset Challenge & Guardrails
Agricultural yield data is fundamentally bounded by sample size: **we only get one yield observation per region, per year**. Backtesting from 1999 to 2025 yields exactly **26 independent training examples** ($N=26$). 

To prevent catastrophic overfitting and model leakage across high-dimensional sequence spaces, strict statistical guardrails were implemented:
* **Curated Feature Space ($F=6$):** Deliberately constrained daily inputs to a compact subset mapping directly to physical agricultural drivers (`mean_temp`, `precipitation`, `et0_evapotranspiration`, `soil_moisture`, `max_vpd`, `shortwave_radiation`) rather than letting the model overfit on arbitrary weather metrics.
* **Rigorous Cross-Validation:** Deployed identical **Leave-One-Year-Out Cross-Validation (LOOCV)**. Target yield detrending and feature scaling variables are completely isolated and re-fit *inside* each fold to prevent forward-looking data leakage.
* **Model Competing Spectrum:** Evaluated a Multilayer Perceptron (MLP), a Random Forest Regressor, and a Gated Recurrent Unit (GRU) network directly against the Ordinary Least Squares (OLS) baseline.

### Model Performance Comparison

Through rigorous cross-validation, the model variants yielded the following out-of-sample dynamics over the 26-year timeline:

| Model | Out-of-Sample $R^2$ | Overfitting Diagnosis / Risk Assessment | Production Verdict |
| :--- | :--- | :--- | :--- |
| **OLS Baseline** | **Baseline ($~0.15-0.20$)** | Low parameter variance; structurally stable but bounds predictive ceiling. | **Retained as Live Signal Baseline** |
| **Multilayer Perceptron (MLP)** | Negative / Near Zero | High sensitivity to seed initializations; unable to generalize on yearly macros. | Rejected |
| **Random Forest Regressor** | Poor Out-of-Sample | Tends to memorize historical extreme anomalies without physical continuity. | Rejected |
| **Gated Recurrent Unit (GRU)** | $< \text{OLS Baseline}$ | Highly exposed to sample-size ceilings; parameters overfit daily temporal sequences. | Rejected (Defensible Finding) |

> **Quantitative Portfolio Verdict:** The GRU sequence network did *not* beat the linear OLS baseline. At $N=26$, the parameter density of sequential deep learning models causes them to overfit to micro weather sequences instead of macro yearly yield indicators. This is a critical, defensible design takeaway: **the system chooses to stick with OLS and parameter-derived climatology for live signal execution** rather than shipping an un-generalizable deep learning model simply because it is complex.

---

## Final Production Model Architecture

The live system utilizes an **OLS/Linear Climatology Engine** wrapped in a **Bayesian Probability Inferencing Layer** to handle incomplete or live intra-season weather runs.

### Handling Incomplete In-Season Weather Data
A critical edge in commodities trading is generating signals *mid-season* before total annual figures are printed. If a signal run is performed in June, July and August data are missing. 

To bridge this gap, the system calculates a **Bayesian Expected Distribution**:
1. It ingests the realized daily historical sequence from March 1st to the current live execution date.
2. It conditions the remaining out-of-sample months on a joint prior derived from 25+ years of regional historical distributions.
3. Rather than assuming flat historical averages (which kills volatility), it samples the posterior predictive weather paths to output an **Expected Crop Stress Distribution Matrix** through Monte Carlo design guidance, optimizing the final yield anomaly estimation before harvest.