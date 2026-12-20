"""Loading and validating the raw AI4I 2020 data."""

import hashlib
from pathlib import Path

import pandas as pd

from pm import config


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw(path: Path = config.RAW_CSV, verify: bool = True) -> pd.DataFrame:
    """Load the raw CSV exactly as published, optionally verifying it.

    The UCI file starts with a UTF-8 byte-order mark, hence ``utf-8-sig``.
    With ``verify=True`` the checksum, shape and column names are checked, so
    any analysis runs on the same version of the data.
    """
    if verify:
        actual = sha256(path)
        if actual != config.RAW_SHA256:
            raise ValueError(
                f"Checksum mismatch for {path}: expected {config.RAW_SHA256}, got {actual}"
            )

    df = pd.read_csv(path, encoding="utf-8-sig")

    if verify:
        if df.shape != config.RAW_SHAPE:
            raise ValueError(f"Expected shape {config.RAW_SHAPE}, got {df.shape}")
        if list(df.columns) != config.EXPECTED_COLUMNS:
            raise ValueError(f"Unexpected columns: {list(df.columns)}")

    return df


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return model features and target, dropping identifier and leakage columns."""
    return df[config.FEATURES].copy(), df[config.TARGET].copy()
