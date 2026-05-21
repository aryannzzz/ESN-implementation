from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, target_names: List[str]
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    rows = []
    for i, name in enumerate(target_names):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        rmse = np.sqrt(mean_squared_error(yt, yp))
        mae = mean_absolute_error(yt, yp)
        r2 = r2_score(yt, yp)
        denom = np.max(yt) - np.min(yt)
        nrmse = rmse / denom if denom != 0 else np.nan
        rows.append({"target": name, "RMSE": rmse, "MAE": mae, "R2": r2, "NRMSE": nrmse})
    df = pd.DataFrame(rows)
    summary = df[["RMSE", "MAE", "R2", "NRMSE"]].mean(numeric_only=True).to_dict()
    return df, summary
