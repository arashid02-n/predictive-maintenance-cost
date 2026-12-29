import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression

from pm import config, data
from pm.features import EngineeredFeatures
from pm.pipeline import ENGINEERED, FEATURE_SETS, RAW, build_pipeline, build_preprocessor


@pytest.fixture(scope="module")
def train():
    return data.load_train()


def test_split_is_stratified_disjoint_and_complete(train):
    X_train, y_train = train
    X_test, y_test = data.load_test(final_evaluation=True)
    assert (len(X_train), len(X_test)) == (8000, 2000)
    assert (y_train.sum(), y_test.sum()) == (271, 68)
    assert X_train.index.intersection(X_test.index).empty
    assert sorted(X_train.index.union(X_test.index)) == list(range(10_000))


def test_split_is_reproducible(train):
    again, _ = data.load_train()
    pd.testing.assert_frame_equal(train[0], again)


def test_test_set_is_locked_by_default():
    with pytest.raises(PermissionError):
        data.load_test()


def test_engineered_values():
    row = pd.DataFrame(
        {"Torque [Nm]": [40.0], "Rotational speed [rpm]": [1500],
         "Process temperature [K]": [310.0], "Air temperature [K]": [300.0]}
    )
    out = EngineeredFeatures().fit_transform(row)
    assert out[config.POWER].iloc[0] == pytest.approx(40 * 50 * np.pi)
    assert out[config.TEMP_DIFF].iloc[0] == pytest.approx(10.0)
    assert config.POWER not in row  # the input is not modified


@pytest.mark.parametrize("feature_set, n_columns", [(RAW, 8), (ENGINEERED, 10)])
def test_preprocessor_output(train, feature_set, n_columns):
    X_train, _ = train
    pre = build_preprocessor(feature_set).fit(X_train)
    Z = pre.transform(X_train)
    assert Z.shape == (8000, n_columns)
    assert not np.isnan(Z).any()
    names = list(pre.get_feature_names_out())
    assert names[:3] == ["Type_H", "Type_L", "Type_M"]
    assert not set(names) & set(config.EXCLUDED_COLUMNS + [config.TARGET])
    np.testing.assert_allclose(Z[:, 3:].mean(axis=0), 0, atol=1e-8)
    np.testing.assert_allclose(Z[:, 3:].std(axis=0), 1, atol=1e-8)


def test_leakage_columns_cannot_pass_through(train):
    X_train, y_train = train
    leaky = X_train.assign(TWF=y_train, UDI=range(len(X_train)))
    clean = build_preprocessor().fit_transform(X_train)
    np.testing.assert_array_equal(build_preprocessor().fit_transform(leaky), clean)


def test_scaler_uses_only_the_rows_it_is_fitted_on(train):
    X_train, _ = train
    part = X_train.iloc[:1000]
    scaler = build_preprocessor(RAW).fit(part).named_steps["encode_scale"].named_transformers_["num"]
    np.testing.assert_allclose(scaler.mean_, part[config.NUMERIC_FEATURES].mean())


def test_sampler_changes_training_only(train):
    X_train, y_train = train
    pipe = build_pipeline(LogisticRegression(max_iter=2000), sampler=SMOTE(random_state=config.SEED))
    pipe.fit(X_train, y_train)
    assert [name for name, _ in pipe.steps] == ["engineer", "encode_scale", "sampler", "model"]
    assert len(pipe.predict(X_train)) == len(X_train)


def test_unknown_feature_set_is_rejected():
    assert len(FEATURE_SETS) == 2
    with pytest.raises(ValueError):
        build_preprocessor("everything")
