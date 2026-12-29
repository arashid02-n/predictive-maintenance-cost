"""Exploratory data analysis helpers (step 2): descriptive statistics, data quality, label checks.

Every function is read-only: it returns a new table and never changes the input.
"""

import pandas as pd

from pm import config

# Rows in which the target disagrees with the failure-mode flags.
FLAG_WITHOUT_FAILURE = "flag set, target 0"
FAILURE_WITHOUT_FLAG = "target 1, no flag"


def describe_by_class(df: pd.DataFrame, columns: list[str] = config.NUMERIC_FEATURES) -> pd.DataFrame:
    """Descriptive statistics of ``columns`` for each target class.

    Returns one row per (feature, class) with count, mean, std, min, quartiles,
    max and skewness.
    """
    grouped = df.groupby(config.TARGET)[columns]
    stats = {
        "count": grouped.count(),
        "mean": grouped.mean(),
        "std": grouped.std(),
        "min": grouped.min(),
        "q1": grouped.quantile(0.25),
        "median": grouped.median(),
        "q3": grouped.quantile(0.75),
        "max": grouped.max(),
        "skew": grouped.skew(),
    }
    table = pd.concat({name: s.stack() for name, s in stats.items()}, axis=1)
    table.index = table.index.set_names(["class", "feature"])
    table = table.swaplevel().loc[columns]
    table["count"] = table["count"].astype(int)
    return table


def data_quality(df: pd.DataFrame) -> pd.Series:
    """Basic quality checks on the whole table: missing values and duplicates."""
    return pd.Series(
        {
            "rows": len(df),
            "columns": df.shape[1],
            "missing values": int(df.isna().sum().sum()),
            "duplicate rows": int(df.duplicated().sum()),
            "duplicate rows (features + target)": int(df.duplicated(config.FEATURES + [config.TARGET]).sum()),
        },
        name="value",
    )


def iqr_outliers(df: pd.DataFrame, columns: list[str] = config.NUMERIC_FEATURES, k: float = 1.5) -> pd.DataFrame:
    """Tukey IQR outliers per column: values below Q1 - k*IQR or above Q3 + k*IQR.

    For reporting only; nothing is removed. Also gives the failure rate among the
    outliers, to show whether they are noise or informative extremes.
    """
    rows = {}
    for col in columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - k * iqr, q3 + k * iqr
        is_out = (df[col] < low) | (df[col] > high)
        rows[col] = {
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower fence": low,
            "upper fence": high,
            "n below": int((df[col] < low).sum()),
            "n above": int((df[col] > high).sum()),
            "n outliers": int(is_out.sum()),
            "share": is_out.mean(),
            "failure rate in outliers": df.loc[is_out, config.TARGET].mean() if is_out.any() else float("nan"),
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "feature"
    return table


def label_inconsistencies(df: pd.DataFrame) -> pd.DataFrame:
    """Rows in which the target and the failure-mode flags disagree.

    Returns the rows with an added ``issue`` column: ``FLAG_WITHOUT_FAILURE``
    (some flag is 1 but the target is 0) or ``FAILURE_WITHOUT_FLAG`` (the target
    is 1 but no flag is set).
    """
    any_flag = df[config.LEAKAGE_COLUMNS].max(axis=1).astype(bool)
    target = df[config.TARGET].astype(bool)
    issue = pd.Series(pd.NA, index=df.index, dtype="object")
    issue[any_flag & ~target] = FLAG_WITHOUT_FAILURE
    issue[~any_flag & target] = FAILURE_WITHOUT_FLAG
    return df.loc[issue.notna()].assign(issue=issue[issue.notna()])


def failure_rate_by(df: pd.DataFrame, by: str | pd.Series) -> pd.DataFrame:
    """Count, failures and failure rate of each group (``by`` is a column name or a grouping Series)."""
    grouped = df.groupby(by, observed=True)[config.TARGET]
    table = grouped.agg(n="size", failures="sum")
    table["failure rate"] = table["failures"] / table["n"]
    return table
