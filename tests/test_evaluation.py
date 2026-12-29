import pytest
from sklearn.model_selection import cross_validate

from pm import config, data, evaluation
from pm.pipeline import PARAM_GRIDS, RAW, build_pipeline, make_models


@pytest.fixture(scope="module")
def train():
    return data.load_train()


def test_every_model_has_a_grid():
    assert make_models().keys() == PARAM_GRIDS.keys()


def test_folds_are_stratified_and_fixed(train):
    X, y = train
    first = [v for _, v in evaluation.make_cv().split(X, y)]
    second = [v for _, v in evaluation.make_cv().split(X, y)]
    assert len(first) == config.CV_FOLDS
    assert all((a == b).all() for a, b in zip(first, second))
    assert {int(y.iloc[v].sum()) for v in first} <= {54, 55}


def test_always_healthy_has_high_accuracy_but_zero_recall(train):
    X, y = train
    search = evaluation.tune(make_models()["Always healthy"], {}, RAW, X, y, n_jobs=1)
    folds = evaluation.fold_scores(search)
    assert folds["accuracy"].mean() == pytest.approx(1 - y.mean())
    assert (folds[["recall", "precision", "f1"]] == 0).all().all()


def test_fold_scores_match_independent_cross_validation(train):
    X, y = train
    model = make_models()["Logistic regression"]
    search = evaluation.tune(model, {"model__alpha": [0.1, 10]}, RAW, X, y, n_jobs=1)
    folds = evaluation.fold_scores(search)
    check = cross_validate(
        build_pipeline(model, RAW).set_params(**search.best_params_), X, y, cv=evaluation.make_cv(), scoring="f1"
    )
    assert folds["f1"].to_numpy() == pytest.approx(check["test_score"])
    assert folds["f1"].mean() == pytest.approx(search.best_score_)
