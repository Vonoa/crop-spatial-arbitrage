# Quarantined — safe to delete

Moved here 2026-08-08 during repo cleanup. Nothing in this folder is tracked by git,
and nothing else in the project references it. Delete the whole `_bin/` folder when
you're happy.

| Item | Why it's here |
| --- | --- |
| `CSI Model/` | Empty folder, left over from the hand-engineered CSI stage. That work lives in `archive/01_csi_hand_engineered/`. |
| `Model Reviews/` | Empty folder. |
| `Model_UK+FR/` | Contained nothing but a stale `.venv` (~25,000 files). Git-ignored, and the UK+FR notebooks are in `archive/04_uk_fr_regional_expansion/`. This is the big OneDrive sync win. |

Deleting from Windows Explorer is faster than any script here — right-click `_bin`,
Delete, then empty the Recycle Bin (OneDrive keeps its own copy until you do).
