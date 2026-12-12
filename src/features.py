"""Reusable feature transformation functions for saved scikit-learn pipelines.

Keeping these functions in a dedicated module (never executed as __main__)
ensures joblib/pickle can safely load saved pipelines from any script or API.
"""

import pandas as pd


def to_without_time(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the raw Time column."""
    return df.drop(columns=["Time"])


def to_hour_of_day(df: pd.DataFrame) -> pd.DataFrame:
    """Replace raw Time (seconds) with cyclical hour_of_day (0 to 24)."""
    out = df.copy()
    out["hour_of_day"] = (out["Time"] % 86400) / 3600.0
    return out.drop(columns=["Time"])
