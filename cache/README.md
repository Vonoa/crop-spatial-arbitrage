# cache/ — regenerable, safe to delete

Nothing in this folder is source. It is all Open-Meteo API pulls and built weather panels
that the notebooks write and re-read to avoid re-fetching. It is git-ignored (only this
README is tracked), so it never reaches GitHub.

**You can delete every other file in here at any time.** Re-running Part A rebuilds what
the current notebooks need; the first rebuild is slow but resumable.

| File | Used by | Status |
| --- | --- | --- |
| `panel_cache_uk_fr_scot_de.npz` | Parts A, B, C, D | **Live** — the current 4-country panel |
| `panel_cache_uk.npz` | Part A | Live (UK-only intermediate) |
| `partC_param_cost.json` | Part C | **Live** -- resumable cache of the parameter-cost noise control. |
| `partC_permutation_null.json` | Part C | **Live** -- resumable cache of the permutation-null draws. Delete to force a full re-run (~25 min). |
| `weather_cache.sqlite` | Part A | Live — Open-Meteo request cache |
| `panel_cache_uk_fr_scot.npz` | — | Stale, from the UK+FR build |
| `panel_cache_uk_fr_scot_ukfr.npz` | — | Stale, from the UK+FR build |
| `weather_cache_uk_fr.sqlite` | — | Stale, from the UK+FR build |
| `weather_cache_model_reviews.sqlite` | — | Stale, from the Phase 2 model comparison |
| `weather_multiregion_cache.sqlite` | — | Stale, Phase 1 |
| `weather_single_region_cache.sqlite` | — | Stale, Phase 1 |
| `weather_sim_cache.sqlite` | — | Stale, Phase 1 |

The seven "stale" entries are ~30 MB and belong to archived notebooks only. Deleting them
costs nothing that the current pipeline uses.
