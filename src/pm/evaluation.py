"""Cross-validated tuning and comparison of models on the training set (step 4)."""

import pandas as pd
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from pm import config
from pm.pipeline import build_pipeline

# All scores refer to the failure class (label 1). Precision is defined as 0 when
# a model predicts no failure at all.
SCORING = {
    "f1": "f1",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "accuracy": "accuracy",
}
SELECTION_METRIC = "f1"


def make_cv() -> StratifiedKFold:
    """The same five stratified folds for every model."""
    return StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)


def tune(model, grid: dict, feature_set: str, X, y, n_jobs: int = 2) -> GridSearchCV:
    """Grid search over ``grid``; the best F1 of the failure class wins, then refit on all of X."""
    search = GridSearchCV(
        build_pipeline(model, feature_set),
        grid,
        scoring=SCORING,
        refit=SELECTION_METRIC,
        cv=make_cv(),
        n_jobs=n_jobs,
        error_score="raise",
    )
    return search.fit(X, y)


def fold_scores(search: GridSearchCV) -> pd.DataFrame:
    """Per-fold validation scores of the selected configuration (rows = folds)."""
    i = search.best_index_
    scores = {
        metric: [search.cv_results_[f"split{k}_test_{metric}"][i] for k in range(search.n_splits_)]
        for metric in SCORING
    }
    return pd.DataFrame(scores, index=pd.RangeIndex(1, search.n_splits_ + 1, name="fold"))


def summarise(folds: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Mean and sample standard deviation over folds, for each group in ``by``."""
    return folds.groupby(by, sort=False)[list(SCORING)].agg(["mean", "std"])
