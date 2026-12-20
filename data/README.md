# Data

## Source

| Field | Value |
|---|---|
| Dataset | AI4I 2020 Predictive Maintenance Dataset |
| Publisher | UCI Machine Learning Repository, dataset id 601 |
| Page | https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset |
| Download URL | https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip |
| Downloaded | 2026-12-20 |
| File | `raw/ai4i2020.csv` (extracted from the zip, unchanged) |
| Size | 522,048 bytes |
| SHA-256 | `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e` |
| Rows × columns | 10,000 × 14 |
| Encoding | UTF-8 with byte-order mark (read with `encoding="utf-8-sig"`) |
| License | CC BY 4.0 |

Citation: Matzka, S. (2020). *Explainable Artificial Intelligence for Predictive Maintenance Applications*. Third International Conference on Artificial Intelligence for Industries (AI4I), pp. 69–74. Dataset: https://doi.org/10.24432/C5HS5C

The data is synthetic by design (the publisher generated it to reflect real industrial predictive maintenance); it is the official published dataset, not data made up for this project.

## Data dictionary

| Column | Meaning | Unit | Type | Scale | Role |
|---|---|---|---|---|---|
| `UDI` | Unique record identifier (1–10,000) | none | categorical | nominal | excluded: identifier |
| `Product ID` | Product identifier; first letter repeats `Type` | none | categorical | nominal | excluded: identifier |
| `Type` | Product quality variant: L low (60%), M medium (30%), H high (10%) | none | categorical | ordinal | feature |
| `Air temperature [K]` | Air temperature | kelvin | continuous | ratio | feature |
| `Process temperature [K]` | Process temperature | kelvin | continuous | ratio | feature |
| `Rotational speed [rpm]` | Spindle rotational speed | rpm | continuous (recorded as integer) | ratio | feature |
| `Torque [Nm]` | Torque | newton-metre | continuous | ratio | feature |
| `Tool wear [min]` | Cumulative tool usage time | minutes | continuous (recorded as integer) | ratio | feature |
| `Machine failure` | Failure during processing of this product (0/1) | none | binary | nominal | **target** |
| `TWF` | Tool wear failure | none | binary | nominal | excluded: leakage |
| `HDF` | Heat dissipation failure | none | binary | nominal | excluded: leakage |
| `PWF` | Power failure | none | binary | nominal | excluded: leakage |
| `OSF` | Overstrain failure | none | binary | nominal | excluded: leakage |
| `RNF` | Random failure | none | binary | nominal | excluded: leakage |

**Why the five failure-mode flags are excluded:** the target is defined from them (`Machine failure` is 1 when any flag is 1), and they are recorded together with the failure itself, so they are unknown at prediction time. A model given them would see the answer.

## Known data issues (verified 2026-12-20)

- **Label inconsistencies, 27 rows:** 18 rows have `RNF = 1` but `Machine failure = 0`; 9 rows have `Machine failure = 1` with no failure-mode flag. Kept as published; analysed in step 2 and reported as a data limitation.
- **Multiple failure modes:** 24 rows have more than one flag set.
- **Rows are ordered, not independent:** in `UDI` order, air temperature changes by at most 0.3 K per row (lag-1 autocorrelation 0.999), and tool wear increases row by row, resetting 119 times (tool replacements). Modelling assumes independent rows (random stratified split); this is a stated assumption and limitation.

## Rules

- `raw/` is read-only. Never edit, re-save or overwrite `raw/ai4i2020.csv`.
- Load it only through `pm.data.load_raw()`, which verifies the checksum, shape and columns.
- Derived data, if any, goes in `processed/` and must be reproducible from code.

## Transformation log

| Date | Step | Change |
|---|---|---|
| 2026-12-20 | 0 | Downloaded and extracted. No changes. |

## Quick facts (verified 2026-12-20)

- Target `Machine failure`: 9,661 healthy (96.61%), 339 failures (3.39%).
- Product `Type`: L 6,000 · M 2,997 · H 1,003.
- No missing values, no duplicate rows.
