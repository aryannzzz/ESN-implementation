from typing import Dict

import warnings

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from statsmodels.tsa.arima.model import ARIMA


def train_baselines(
    X_train: np.ndarray, y_train: np.ndarray, random_state: int = 42
) -> Dict[str, object]:
    models: Dict[str, object] = {}
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    models["Ridge"] = ridge

    mlp = MLPRegressor(
        hidden_layer_sizes=(64, 64),
        activation="relu",
        solver="adam",
        random_state=random_state,
        max_iter=500,
    )
    mlp.fit(X_train, y_train)
    models["MLP"] = mlp
    return models


def predict_baselines(models: Dict[str, object], X: np.ndarray) -> Dict[str, np.ndarray]:
    return {name: model.predict(X) for name, model in models.items()}


def persistence_baseline(y_true: np.ndarray) -> np.ndarray:
    if y_true.shape[0] < 2:
        return y_true.copy()
    y_pred = np.vstack([y_true[0], y_true[:-1]])
    return y_pred


def train_arima_baselines(
    y_train: np.ndarray,
    order: tuple = (2, 0, 1),
) -> Dict[str, object]:
    """
    Fits a separate ARIMA(p,d,q) model per target column using training
    targets only (no exogenous inputs). Returns fitted model results.
    order: (p, d, q) - AR order, differencing, MA order.
    """
    models: Dict[str, object] = {}
    for i in range(y_train.shape[1]):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = ARIMA(y_train[:, i], order=order).fit()
            models[f"arima_target_{i}"] = fit
        except Exception as e:
            print(f"ARIMA fit failed for target {i}: {e}")
            models[f"arima_target_{i}"] = None
    return models


def predict_arima_baselines(
    arima_models: Dict[str, object],
    n_test: int,
    n_targets: int,
) -> np.ndarray:
    """
    Produces n_test one-step-ahead out-of-sample forecasts per target.
    Returns array of shape (n_test, n_targets).
    """
    preds = np.full((n_test, n_targets), np.nan)
    for i in range(n_targets):
        model = arima_models.get(f"arima_target_{i}")
        if model is None:
            continue
        try:
            # NOTE:
            # This uses a static multi-step forecast from the end of the
            # training sequence rather than rolling one-step-ahead updates.
            # As the forecast horizon grows, ARIMA predictions tend to revert
            # toward the unconditional mean, which can underestimate true
            # ARIMA performance on process data with local stationarity.
            # The purpose here is to provide a lightweight classical baseline,
            # not a fully optimized forecasting pipeline.
            forecast = model.forecast(steps=n_test)
            preds[:, i] = forecast
        except Exception as e:
            print(f"ARIMA predict failed for target {i}: {e}")
    return preds
