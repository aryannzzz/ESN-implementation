import json
import os
import random
from typing import Dict, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def chronological_split(
    X: np.ndarray,
    y: np.ndarray,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    n_samples = X.shape[0]
    if n_samples < 3:
        raise ValueError("Need at least 3 samples for train/val/test split.")
    train_end = int(n_samples * train_frac)
    val_end = train_end + int(n_samples * val_frac)
    if train_end < 1 or val_end <= train_end or val_end >= n_samples:
        raise ValueError("Invalid split fractions for dataset length.")
    return (
        X[:train_end],
        y[:train_end],
        X[train_end:val_end],
        y[train_end:val_end],
        X[val_end:],
        y[val_end:],
        {"train_end": train_end, "val_end": val_end, "n_samples": n_samples},
    )


def fit_scalers(X_train: np.ndarray) -> StandardScaler:
    x_scaler = StandardScaler()
    x_scaler.fit(X_train)
    return x_scaler


def fit_y_scaler(y_train: np.ndarray) -> StandardScaler:
    """Return a StandardScaler fitted on training targets."""
    y_scaler = StandardScaler()
    y_scaler.fit(y_train)
    return y_scaler


def save_json(path: str, obj: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
