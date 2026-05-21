import os
import re
from typing import List, Optional, Tuple

import pandas as pd


def _find_csv_files(data_path: str) -> List[str]:
    if os.path.isdir(data_path):
        files = [
            os.path.join(data_path, f)
            for f in os.listdir(data_path)
            if f.lower().endswith(".csv")
        ]
        return sorted(files)
    if os.path.isfile(data_path):
        return [data_path]
    return []


def _infer_target_cols(columns: List[str]) -> List[str]:
    # Match common quality-variable naming patterns used in SRU datasets.
    pattern = re.compile(r"(h2s|so2|^out\d*$)", re.IGNORECASE)
    return [c for c in columns if pattern.search(c.strip())]


def _infer_time_col(columns: List[str]) -> Optional[str]:
    for c in columns:
        if c.lower() in {"time", "timestamp", "datetime", "date"}:
            return c
    return None


def _print_summary(
    df: pd.DataFrame,
    input_cols: List[str],
    target_cols: List[str],
    time_col: Optional[str],
) -> None:
    print("Dataset summary:")
    print(f"  Samples: {len(df)}")
    print(f"  Inputs: {len(input_cols)}")
    print(f"  Targets: {len(target_cols)}")
    missing = df[input_cols + target_cols].isna().sum().sum()
    print(f"  Missing values (inputs+targets): {missing}")
    stats = df[input_cols + target_cols].describe().T[["mean", "std", "min", "max"]]
    print("  Basic statistics (mean/std/min/max):")
    print(stats)
    if time_col and time_col in df.columns:
        time_series = df[time_col]
        if pd.api.types.is_datetime64_any_dtype(time_series):
            diffs = time_series.sort_values().diff().dropna()
            if not diffs.empty:
                median_dt = diffs.median()
                print(f"  Median time step: {median_dt}")


def load_sru_data(
    data_path: Optional[str],
    target_cols: Optional[List[str]] = None,
    time_col: Optional[str] = None,
    drop_cols: Optional[List[str]] = None,
    combine_files: bool = False,
) -> Tuple[pd.DataFrame, List[str], List[str], Optional[str]]:
    if data_path is None:
        raise FileNotFoundError(
            "No data_path provided. Provide --data-path or place a CSV in data/."
        )
    files = _find_csv_files(data_path)
    if not files:
        raise FileNotFoundError(f"No CSV files found at {data_path}.")
    if len(files) > 1 and not combine_files:
        print(
            f"Found multiple CSV files. Using the first file: {os.path.basename(files[0])}"
        )
    if combine_files:
        frames = [pd.read_csv(f) for f in files]
        df = pd.concat(frames, axis=0, ignore_index=True)
    else:
        df = pd.read_csv(files[0])
    # Strip leading/trailing whitespace from column names (CSV artefact).
    df.columns = df.columns.str.strip()
    if drop_cols:
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    if time_col is None:
        time_col = _infer_time_col(df.columns.tolist())
    if time_col and time_col in df.columns:
        df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if target_cols is None:
        target_cols = _infer_target_cols(df.columns.tolist())
        if not target_cols:
            raise ValueError("Could not infer target columns. Provide --target-cols.")
    for c in target_cols:
        if c not in df.columns:
            raise ValueError(f"Target column not found: {c}")
    input_cols = [c for c in numeric_cols if c not in target_cols]
    if time_col and time_col in input_cols:
        input_cols.remove(time_col)
    _print_summary(df, input_cols, target_cols, time_col)
    return df, input_cols, target_cols, time_col
