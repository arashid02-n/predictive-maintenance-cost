import numpy as np
import pytest
from sklearn.metrics import recall_score

from pm import config, data, evaluation
from pm.pipeline import (
    CLASS_WEIGHT, IMBALANCE_CASES, NO_CORRECTION, SELECTED_PARAMS, SMOTE_CASE, build_imbalance_pipeline,
)


@pytest.fixture(scope="module")
def train():
    return data.load_train()


@pytest.mark.parametrize("model_name", SELECTED_PARAMS)
def test_cases_differ_only_in_the_treatment(model_name):
    pipes = {case: build_imbalance_pipeline(model_name, case) for case in IMBALANCE_CASES}
    params = {case: p.named_steps["model"].get_params() for case, p in pipes.items()}
    assert params[NO_CORRECTION] == params[SMOTE_CASE]
    assert params[NO_CORRECTION]["class_weight"] is None
    assert params[CLASS_WEIGHT] == {**params[NO_CORRECTION], "class_weight": "balanced"}
    assert [("sampler" in p.named_steps) for p in pipes.values()] == [False, False, True]
    assert SELECTED_PARAMS[model_name].items() <= params[NO_CORRECTION].items()


def test_smote_balances_the_fitting_rows_only(train):
    X, y = train
    pipe = build_imbalance_pipeline("LightGBM", SMOTE_CASE)
    Z = pipe[:-2].fit_transform(X)
    Z_new, y_new = pipe.named_steps["sampler"].fit_resample(Z, y)
    assert (y_new == 0).sum() == (y_new == 1).sum() == (y == 0).sum()
    np.testing.assert_array_equal(Z_new[: len(Z)], Z)  # original rows are kept, synthetic ones appended
    assert len(pipe.fit(X, y).predict(X)) == len(X)


def test_out_of_fold_probabilities_match_fold_scores(train):
    X, y = train
    folds, proba = evaluation.cross_validated_run(build_imbalance_pipeline("LightGBM", NO_CORRECTION), X, y, n_jobs=1)
    assert len(folds) == config.CV_FOLDS and proba.notna().all()
    for k, (_, rows) in enumerate(evaluation.make_cv().split(X, y), start=1):
        assert recall_score(y.iloc[rows], proba.iloc[rows] > 0.5) == pytest.approx(folds.loc[k, "recall"])


def test_paired_t_test_by_hand():
    # differences 1, 2, 3, 4, 5: mean 3, SD sqrt(2.5), t = 3 / sqrt(2.5 / 5)
    out = evaluation.paired_t_test([2, 4, 6, 8, 10], [1, 2, 3, 4, 5])
    assert out["mean difference"] == 3 and out["df"] == 4
    assert out["t"] == pytest.approx(3 / np.sqrt(0.5))
    assert out["CI low"] == pytest.approx(3 - 2.776445 * np.sqrt(0.5), abs=1e-5)


def test_unknown_case_is_rejected():
    with pytest.raises(ValueError):
        build_imbalance_pipeline("LightGBM", "undersampling")
