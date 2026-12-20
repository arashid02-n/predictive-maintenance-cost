# Progress

The project's memory. Read this first; it should be enough to continue with no other context. Update it after every significant change.

## Current status

- **Done:** step 0 (repository, data, environment, docs, CI); step 1 (reviewed, corrected, report sections 2–3 written).
- **Next:** step 2, EDA and data quality (Stats). Include the moved label-consistency analysis (27 rows) and IQR outliers.
- **Waiting on:** Stats teammate to confirm the step 1 corrections.
- **Blockers:** none.

## Next step in detail: step 2 (EDA and data quality)

Kick-off message sent to the group on 2026-12-20. Owner writes all code; Stats writes interpretation and report section 4. Course brief: the schedule PDF in the project folder (git-ignored), step 2.

**Code (owner), notebook `notebooks/02_eda.ipynb`, figures `figures/02_*.png`:**
1. Descriptive statistics of numeric features by class: mean, median, std, quartiles, skewness.
2. Data quality: missing values, duplicates, IQR outliers (report only, do not remove).
3. Label consistency: the 27 rows (18 `RNF=1` with target 0; 9 failures with no mode flag).
4. At least 6 charts: (1) target class balance; (2) histogram/box plot of each numeric feature by class; (3) correlation heatmap; (4) torque vs. rotational speed coloured by failure; (5) failure rate by tool wear; (6) failure rate by product type L/M/H.
5. Send figures and tables to Stats.

**Stats:** 2–3 sentences under each chart ("what we see" / "what it means for modelling"), interpretation of the descriptive table, outlier and label-inconsistency text for "data limitations", report section 4 (`04_eda.docx`) with the descriptive table.

**Done when:** notebook runs top to bottom in CI, 6+ charts saved, section 4 written.

**State on 2026-12-20:** not started; owner approval needed before writing the notebook.

## Steps

A step is done only when its code, figures **and report section(s)** are ready (see CLAUDE.md). Report sections follow the course's 11-section template.

| Step | Week | Topic | Owner | Report sections | Status |
|---|---|---|---|---|---|
| 0 | 1 | Setup and data download | CS | none | done |
| 1 | 1 | Problem and data dictionary | Stats | 2, 3 | done |
| 2 | 2 | EDA and data quality (≥ 6 charts) | Stats | 4 | not started |
| 3 | 2 | Preprocessing, feature engineering, split | CS | 5, 6 | not started |
| 4 | 3 | Baseline + RF + LightGBM, tuning (5-fold CV) | CS | 7 | not started |
| 5 | 3 | Challenge 1: class imbalance | CS (run), Stats (analysis) | 8a | not started |
| 6 | 4 | Challenge 2: feature importance | Stats | 8b | not started |
| 7 | 4 | Final test, error and cost analysis | Stats (CS runs code) | 9, 10 | not started |
| 8 | 5 | Summary, merge and final edit of the report | shared | 1 (+ 11 collected along the way) | not started |
| 9 | 5 | Slides and defence | shared | none | not started |

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-12-20 | Repository and code in English; report and slides in Persian | Repo is a public portfolio piece; the course is in Persian |
| 2026-12-20 | Public GitHub repo `predictive-maintenance-cost`, MIT license | Portfolio visibility |
| 2026-12-20 | LightGBM as the gradient-boosting model | Brief allows XGBoost or LightGBM; LightGBM is faster |
| 2026-12-20 | Shared logic in `src/pm/` with pytest + CI, beyond the brief's folder list | Reproducibility and code quality |
| 2026-12-20 | Raw CSV committed to the repo | CC BY 4.0 allows it; clone-and-run without a download step |
| 2026-12-20 | Course schedule PDF kept outside the repo | Internal course document; repo is public |
| 2026-12-20 | All Python code (every step) is written by the repo owner (CS); Stats group does interpretation and report text | Stats teammates do not write code; keeps one consistent codebase |
| 2026-12-20 | Report written step by step (each step writes its sections), not all in step 8 | Sections are written while the work is fresh; week 5 stays a real buffer |
| 2026-12-20 | Report and slides in Word, Persian, one file per section, in git-ignored `report/` and `slides/` | Report is for the course exam only, not the portfolio; teammates use Word; separate files avoid edit conflicts |

## Log

### 2026-12-20 · Step 0
- Downloaded `ai4i2020.csv` from UCI; recorded source, date, SHA-256 and shape in `data/README.md`. The file has a UTF-8 BOM.
- Verified: 10,000 × 14, no missing values, no duplicates, 339 failures (3.39%).
- Added `src/pm/config.py` (seed, paths, column roles) and `src/pm/data.py` (verified loading, feature/target split).
- Added 8 tests in `tests/test_data.py`; all pass. GitHub Actions runs them on every push.
- Pinned dependencies in `requirements.txt` (Python 3.12).
- Added `notebooks/00_template.ipynb`; it runs top to bottom.
- Wrote README, ARCHITECTURE, CLAUDE and this file.

### 2026-12-20 · Report plan
- Report sections are now part of each step's definition of done; mapping added to the steps table.
- `report/` and `slides/` removed from the repo and git-ignored; they exist only locally (`report/sections/` created, empty).

### 2026-12-20 · Step 1
- Reviewed the Stats group's step 1 text; all numbers verified against the data (10,000 × 14, 339 failures, 27 label inconsistencies, 7 excluded columns).
- Corrections applied while writing report sections 2, 3 and 11 (local Word files): independence stated as an assumption, explicit leakage reason (target is defined from the flags), "no unit" for binary columns, `Type` = quality variant with real shares 60/30/10, text restructured into sections 2–3, references added.
- Label-consistency details moved to step 2 (brief places them there).
- Repo: data dictionary and known data issues in `data/README.md`; modelling assumptions in `ARCHITECTURE.md`; 2 new tests (label inconsistencies, Product ID) → 10 tests.
