# Predictive Maintenance & Maintenance-Cost Analysis

[![tests](https://github.com/arashid02-n/predictive-maintenance-cost/actions/workflows/tests.yml/badge.svg)](https://github.com/arashid02-n/predictive-maintenance-cost/actions/workflows/tests.yml)

Predicting machine failures on the [AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) dataset and turning the model into a maintenance decision: which alert threshold minimises the total cost of missed failures and unnecessary inspections.

Team project for the Data Mining course (Ferdowsi University of Mashhad), built by a statistics group and a computer science group.

> **Status:** steps 0–4 of 9 complete (data, EDA, preprocessing pipeline, tuned models). See [progress.md](progress.md).

## The problem

Only 3.39% of the 10,000 records are failures, so a model that always predicts "healthy" scores 96.6% accuracy while catching nothing. The project therefore optimises recall and F1 on the failure class, handles class imbalance without leaking test data, and evaluates models by maintenance cost, not accuracy.

## Approach

1. Data dictionary and removal of leakage columns (the five failure-mode flags) and identifiers.
2. Exploratory analysis and data-quality checks.
3. A leakage-safe scikit-learn pipeline with physically meaningful engineered features (power, temperature difference).
4. Logistic regression baseline, random forest and LightGBM, tuned with stratified 5-fold cross-validation.
5. Class imbalance: no correction vs. class weights vs. SMOTE inside the pipeline, compared with paired t-tests.
6. Feature importance (mutual information, permutation importance) and a reduced-feature model.
7. One-time evaluation on a held-out test set, McNemar's test, error analysis, and cost-based threshold selection.

Design details: [ARCHITECTURE.md](ARCHITECTURE.md).

## Reproduce

Requires Python 3.12.

```bash
git clone https://github.com/arashid02-n/predictive-maintenance-cost.git
cd predictive-maintenance-cost
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest                       # verifies the data checksum, shape and column roles
jupyter lab notebooks/       # start from 00_template.ipynb
```

All randomness uses `random_state=42`.

## Repository layout

```
data/raw/        original dataset, unchanged (see data/README.md)
src/pm/          shared code: configuration, data loading, pipeline
notebooks/       one notebook per step, numbered (00_template, 02_eda, ...)
tests/           automated checks, run in CI
figures/         generated charts, numbered by step
```

The course report and defence slides are written in Persian and kept outside this repository.

## Data

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, CC BY 4.0. Source, checksum and download date: [data/README.md](data/README.md).

## License

Code: [MIT](LICENSE). Data: CC BY 4.0, © its original author.
