"""Tests for the step 2 EDA helpers, on the real data and on small hand-made tables."""

import pandas as pd
import pytest

from pm import config, eda
from pm.data import load_raw


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return load_raw()


def _toy(target, flags=None, value=None):
    """Small table with the real column roles; all flags 0 unless given."""
    n = len(target)
    df = pd.DataFrame({config.TARGET: target, "x": value if value is not None else range(n)})
    for col in config.LEAKAGE_COLUMNS:
        df[col] = 0
    for col, rows in (flags or {}).items():
        df.loc[rows, col] = 1
    return df


def test_describe_by_class_shape_and_counts(raw):
    table = eda.describe_by_class(raw)
    assert table.shape == (2 * len(config.NUMERIC_FEATURES), 9)
    counts = table.xs(config.NUMERIC_FEATURES[0])["count"]
    assert counts.to_dict() == {0: 9661, 1: 339}


def test_describe_by_class_matches_pandas(raw):
    table = eda.describe_by_class(raw)
    col = "Torque [Nm]"
    failures = raw.loc[raw[config.TARGET] == 1, col]
    assert table.loc[(col, 1), "mean"] == pytest.approx(failures.mean())
    assert table.loc[(col, 1), "median"] == pytest.approx(failures.median())
    assert table.loc[(col, 1), "skew"] == pytest.approx(failures.skew())


def test_data_quality_on_raw(raw):
    q = eda.data_quality(raw)
    assert q["rows"] == 10_000
    assert q["missing values"] == 0
    assert q["duplicate rows"] == 0


def test_iqr_outliers_toy():
    df = _toy(target=[0, 0, 0, 0, 0, 1], value=[1, 2, 3, 4, 5, 100])
    table = eda.iqr_outliers(df, columns=["x"])
    assert table.loc["x", "n above"] == 1
    assert table.loc["x", "n below"] == 0
    assert table.loc["x", "failure rate in outliers"] == 1.0


def test_iqr_outliers_does_not_modify_input(raw):
    before = raw.copy()
    eda.iqr_outliers(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_label_inconsistencies_toy():
    # row 1: flag without failure; row 2: failure without flag; row 3: consistent failure
    df = _toy(target=[0, 0, 1, 1], flags={"RNF": [1], "TWF": [3]})
    found = eda.label_inconsistencies(df)
    assert found["issue"].to_dict() == {1: eda.FLAG_WITHOUT_FAILURE, 2: eda.FAILURE_WITHOUT_FLAG}


def test_label_inconsistencies_on_raw(raw):
    counts = eda.label_inconsistencies(raw)["issue"].value_counts()
    assert counts[eda.FLAG_WITHOUT_FAILURE] == 18
    assert counts[eda.FAILURE_WITHOUT_FLAG] == 9


def test_failure_rate_by_type(raw):
    table = eda.failure_rate_by(raw, "Type")
    assert table["n"].sum() == 10_000
    assert table["failures"].sum() == 339
    assert table.loc["L", "failure rate"] == pytest.approx(235 / 6000)
