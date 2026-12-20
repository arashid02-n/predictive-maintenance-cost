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
