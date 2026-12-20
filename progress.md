# Progress

The project's memory. Read this first; it should be enough to continue with no other context. Update it after every significant change.

## Current status

- **Done:** step 0 (repository, data, environment, docs, CI).
- **Next:** review the step 1 deliverables (data dictionary, excluded columns, problem statement) sent by the statistics group.
- **Blockers:** none.

## Steps

| Step | Week | Topic | Owner | Status |
|---|---|---|---|---|
| 0 | 1 | Setup and data download | CS | done |
| 1 | 1 | Problem and data dictionary | Stats | received, to review |
| 2 | 2 | EDA and data quality (≥ 6 charts) | Stats | not started |
| 3 | 2 | Preprocessing, feature engineering, split | CS | not started |
| 4 | 3 | Baseline + RF + LightGBM, tuning (5-fold CV) | CS | not started |
| 5 | 3 | Challenge 1: class imbalance | CS (run), Stats (analysis) | not started |
| 6 | 4 | Challenge 2: feature importance | Stats | not started |
| 7 | 4 | Final test, error and cost analysis | Stats (CS runs code) | not started |
| 8 | 5 | Report | shared | not started |
| 9 | 5 | Slides and defence | shared | not started |

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-12-20 | Repository and code in English; report and slides in Persian | Repo is a public portfolio piece; the course is in Persian |
| 2026-12-20 | Public GitHub repo `predictive-maintenance-cost`, MIT license | Portfolio visibility |
| 2026-12-20 | LightGBM as the gradient-boosting model | Brief allows XGBoost or LightGBM; LightGBM is faster |
| 2026-12-20 | Shared logic in `src/pm/` with pytest + CI, beyond the brief's folder list | Reproducibility and code quality |
| 2026-12-20 | Raw CSV committed to the repo | CC BY 4.0 allows it; clone-and-run without a download step |
| 2026-12-20 | Course schedule PDF kept outside the repo | Internal course document; repo is public |

## Log

### 2026-12-20 · Step 0
- Downloaded `ai4i2020.csv` from UCI; recorded source, date, SHA-256 and shape in `data/README.md`. The file has a UTF-8 BOM.
- Verified: 10,000 × 14, no missing values, no duplicates, 339 failures (3.39%).
- Added `src/pm/config.py` (seed, paths, column roles) and `src/pm/data.py` (verified loading, feature/target split).
- Added 8 tests in `tests/test_data.py`; all pass. GitHub Actions runs them on every push.
- Pinned dependencies in `requirements.txt` (Python 3.12).
- Added `notebooks/00_template.ipynb`; it runs top to bottom.
- Wrote README, ARCHITECTURE, CLAUDE and this file.
