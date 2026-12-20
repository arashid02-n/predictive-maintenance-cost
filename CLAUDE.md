# CLAUDE.md

Instructions for AI coding agents working in this repository.

## Context

Team course project (Data Mining): predict machine failures on the AI4I 2020 dataset and choose a cost-optimal alert threshold. Ten steps (0–9) over five weeks, shared between a statistics group and a computer science group. The owner is a computer science student who will also show this repository on their résumé, so quality must be professional.

Start every session by reading [progress.md](progress.md), then [ARCHITECTURE.md](ARCHITECTURE.md).

## Hard rules

1. **Seed:** every random operation uses `random_state=config.SEED` (42).
2. **No leakage columns:** TWF, HDF, PWF, OSF, RNF, UDI and Product ID never enter a model. Use `config.FEATURES`, never a hand-written column list.
3. **Test set is locked** until step 7 and is evaluated exactly once.
4. **SMOTE, scaling and encoding live inside the Pipeline**, so they are fitted on training folds only.
5. **Raw data is read-only.** Load it only with `pm.data.load_raw()`. Never use synthetic or substitute data.
6. **Fixed stack:** Python, pandas, scikit-learn, imbalanced-learn, LightGBM, statsmodels, matplotlib/seaborn. Ask before adding a dependency; pin it in `requirements.txt`.
7. **Naming:** notebooks `NN_topic.ipynb`, figures `NN_name.png`, `NN` = step number.

## Working rules

- Do not build or change anything without the owner's approval. Propose first, then act.
- Reusable logic goes in `src/pm/` with tests in `tests/`; notebooks call it.
- Before committing: `pytest` passes and changed notebooks run top to bottom (`jupyter nbconvert --to notebook --execute`).
- Repository content is in English. The owner talks in Persian; reply in Persian.
- This repository is public: no personal data, teammates' names or internal course documents.
- After every significant change, update `progress.md` (status + dated log entry) and, if the design changed, `ARCHITECTURE.md`.

## Commands

```bash
source .venv/bin/activate
pytest
jupyter nbconvert --to notebook --execute --inplace notebooks/<file>.ipynb
```
