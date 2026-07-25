# 01 — Hand-engineered Crop Stress Index (Phase 1)

The original engine. Daily weather (1 March – 31 August, 184 days per season) fed into a
deterministic, parameter-driven stress function with three components:

1. **Heat stress** — threshold-based degree-day accumulation.
2. **Drought stress** — localised $P - ET_0$ moisture balance.
3. **Disease risk (*Ramularia*)** — rolling multi-day humidity and shortwave radiation
   thresholds with biological lags.

The CSI score was then regressed linearly against detrended regional yield.

## Files

| File | Role |
| --- | --- |
| `Weather_CSI-Yeild-LR.py` | Single-region CSI → yield linear regression |
| `Weather_Predicting_Part.py` | Weather ingestion and forward-fill of the unobserved tail of the season |
| `MultiReigion.py` | Extension of the same index across multiple regions |

## Why it was rejected

Calibrating natively across geographic zones exposed high structural noise. Extended
back to 1999, regional regressions returned $R^2 < 0.15$ on every uncalibrated secondary
region. A single fixed hand-engineered relationship cannot capture localised non-linear
weather sensitivity elsewhere, which makes the cross-regional signal — the entire point
of the project — unreliable.

This is what motivated Phase 2: learn the stress function from data instead of asserting it.
