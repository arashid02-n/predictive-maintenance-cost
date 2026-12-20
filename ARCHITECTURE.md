# Architecture

How the code is organised and how data flows from the raw CSV to the cost recommendation. Parts marked **planned** are designed but not yet built; update the marker to **implemented** when they land.

## Data flow

```
data/raw/ai4i2020.csv
   │  pm.data.load_raw()          verify checksum, shape, columns        [implemented]
   ▼
raw DataFrame (10,000 × 14)
   │  pm.data.split_xy()          drop identifiers + leakage columns     [implemented]
   ▼
X (6 features), y (Machine failure)
   │  stratified 80/20 split, random_state=42                            [planned, step 3]
   ├──────────────────────────────► test set: LOCKED until step 7
   ▼
train set
   │  imblearn Pipeline, fitted inside each CV fold                      [planned, steps 3–5]
   │    1. feature engineering (power, temperature difference)
   │    2. one-hot encode Type, standardise numeric features
   │    3. SMOTE (optional; training folds only)
   │    4. model: logistic regression | random forest | LightGBM
   ▼
stratified 5-fold CV, selection metric: F1 of the failure class         [planned, step 4]
   │  imbalance study (step 5), feature importance (step 6)
   ▼
final models evaluated ONCE on the test set                              [planned, step 7]
   │  metrics, confusion matrix, McNemar, error analysis
   ▼
threshold vs. total maintenance cost → recommended threshold            [planned, step 7]
```

## Modules

| Module | Responsibility | Used by | Status |
|---|---|---|---|
| `pm.config` | Seed, paths, checksum, column roles (features, target, excluded) | everything | implemented |
| `pm.data` | Load and verify raw data; split features/target | all notebooks | implemented |
| `pm.features` | Engineered features as a scikit-learn transformer | step 3 | planned |
| `pm.pipeline` | Build the preprocessing + (SMOTE) + model pipeline | steps 3–7 | planned |
| `pm.evaluation` | CV runner, metrics, statistical tests, cost curve | steps 4–7 | planned |

Notebooks contain analysis and narrative; reusable logic lives in `src/pm/` and is covered by tests.

## Leakage guards

These are the project's hard invariants. Each one should be enforced in code, not only by convention.

| Invariant | Where it is enforced |
|---|---|
| Failure-mode flags (TWF, HDF, PWF, OSF, RNF) and identifiers (UDI, Product ID) never reach a model | `config.EXCLUDED_COLUMNS`; `data.split_xy` selects `config.FEATURES` only; tested in `tests/test_data.py` |
| Everything is computed on one verified data version | `data.load_raw` checks SHA-256, shape and column names |
| Scaling, encoding and SMOTE are fitted on training folds only | inside the `imblearn` Pipeline (planned, step 3) |
| The test set is used exactly once, in step 7 | split produced in one place (planned, step 3) |
| All randomness uses seed 42 | `config.SEED` |

## Modelling assumptions

- **Independent rows.** Rows are ordered by `UDI` and some features carry over between rows (air temperature drifts slowly; tool wear accumulates until a tool change). The brief's random stratified split treats rows as independent; this is a stated limitation, not a verified property. Details: `data/README.md`.
- **Labels as published.** The 27 rows where the target and failure-mode flags disagree are kept unchanged.

## Outputs and naming

| Output | Location | Naming |
|---|---|---|
| Notebooks | `notebooks/` | `NN_topic.ipynb`, `NN` = step number (e.g. `02_eda.ipynb`) |
| Figures | `figures/` | `NN_short_name.png` (e.g. `02_class_balance.png`) |

The course report (Persian, Word) and slides live in local `report/` and `slides/` folders, which are git-ignored. Figures are shared: the report embeds them from `figures/`.

## Technology

Python 3.12 · pandas · scikit-learn · imbalanced-learn · LightGBM · statsmodels · matplotlib/seaborn · pytest · GitHub Actions. Exact versions in `requirements.txt`.
