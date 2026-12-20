"""Checks that the raw data is the expected version and the column roles are sound."""

import pandas as pd
import pytest

from pm import config
from pm.data import load_raw, sha256, split_xy


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return load_raw()


def test_checksum_matches_recorded_download():
    assert sha256(config.RAW_CSV) == config.RAW_SHA256


def test_shape_and_columns(raw):
    assert raw.shape == config.RAW_SHAPE
    assert list(raw.columns) == config.EXPECTED_COLUMNS


def test_target_is_binary(raw):
    assert set(raw[config.TARGET].unique()) == {0, 1}


def test_no_missing_values(raw):
    assert not raw.isna().any().any()


def test_product_type_levels(raw):
    assert set(raw["Type"].unique()) == {"L", "M", "H"}


def test_column_roles_do_not_overlap():
    features, excluded = set(config.FEATURES), set(config.EXCLUDED_COLUMNS)
    assert not features & excluded
    assert config.TARGET not in features | excluded


def test_split_xy_excludes_leakage_and_ids(raw):
    X, y = split_xy(raw)
    assert list(X.columns) == config.FEATURES
    assert not set(X.columns) & set(config.EXCLUDED_COLUMNS)
    assert y.name == config.TARGET
    assert len(X) == len(y) == config.RAW_SHAPE[0]


def test_known_label_inconsistencies(raw):
    """The 27 inconsistent labels documented in data/README.md (step 1)."""
    any_flag = raw[config.LEAKAGE_COLUMNS].max(axis=1)
    target = raw[config.TARGET]
    flag_without_failure = raw[(any_flag == 1) & (target == 0)]
    failure_without_flag = (any_flag == 0) & (target == 1)
    assert len(flag_without_failure) == 18
    assert flag_without_failure["RNF"].eq(1).all()
    assert failure_without_flag.sum() == 9


def test_product_id_repeats_type(raw):
    assert raw["Product ID"].is_unique
    assert (raw["Product ID"].str[0] == raw["Type"]).all()


def test_corrupted_file_is_rejected(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_bytes(config.RAW_CSV.read_bytes()[:-10])
    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_raw(bad)
