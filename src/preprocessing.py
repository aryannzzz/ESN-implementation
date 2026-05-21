from typing import List

import pandas as pd


def handle_missing(df: pd.DataFrame, cols: List[str], method: str = "interpolate") -> pd.DataFrame:
    missing_total = df[cols].isna().sum().sum()
    if missing_total == 0:
        return df
    print(f"Missing values detected in selected columns: {missing_total}")
    df = df.copy()
    if method == "interpolate":
        df[cols] = df[cols].interpolate(method="linear", limit_direction="both")
        df[cols] = df[cols].fillna(method="ffill").fillna(method="bfill")
    elif method == "drop":
        before = len(df)
        df = df.dropna(subset=cols)
        after = len(df)
        print(f"Dropped {before - after} rows with missing values.")
    else:
        raise ValueError(f"Unknown missing value method: {method}")
    remaining = df[cols].isna().sum().sum()
    if remaining > 0:
        print(f"Remaining missing values after processing: {remaining}")
    return df


def build_features_targets(
    df: pd.DataFrame, input_cols: List[str], target_cols: List[str]
):
    X = df[input_cols].to_numpy()
    y = df[target_cols].to_numpy()
    return X, y
