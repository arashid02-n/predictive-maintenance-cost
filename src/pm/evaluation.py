"""Cross-validated tuning and comparison of models on the training set (steps 4 and 5)."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate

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


def cross_validated_run(pipeline, X, y, n_jobs: int = 2) -> tuple[pd.DataFrame, pd.Series]:
    """Per-fold scores and out-of-fold failure probabilities from the same five fits."""
    cv = make_cv()
    result = cross_validate(
        pipeline, X, y, cv=cv, scoring=SCORING, n_jobs=n_jobs, return_estimator=True, error_score="raise"
    )
    folds = pd.DataFrame(
        {metric: result[f"test_{metric}"] for metric in SCORING},
        index=pd.RangeIndex(1, cv.get_n_splits() + 1, name="fold"),
    )
    proba = pd.Series(np.nan, index=X.index, name="failure probability")
    for fitted, (_, rows) in zip(result["estimator"], cv.split(X, y)):
        proba.iloc[rows] = fitted.predict_proba(X.iloc[rows])[:, 1]
    return folds, proba


def paired_t_test(a: pd.Series, b: pd.Series, confidence: float = 0.95) -> dict:
    """Two-sided paired t-test of ``a - b`` over the folds (df = folds - 1)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    test = stats.ttest_rel(a, b)
    half = stats.t.ppf((1 + confidence) / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return {
        "mean difference": d.mean(),
        "SD of differences": d.std(ddof=1),
        "t": float(test.statistic),
        "df": n - 1,
        "p": float(test.pvalue),
        "CI low": d.mean() - half,
        "CI high": d.mean() + half,
    }
