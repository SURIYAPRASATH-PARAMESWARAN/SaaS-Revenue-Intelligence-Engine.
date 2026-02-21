from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd


@dataclass
class ForecastResult:
    name: str
    y_true: np.ndarray
    y_pred: np.ndarray

    def metrics(self) -> Dict[str, float]:
        err = self.y_true - self.y_pred
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err**2)))
        mape = float(np.mean(np.abs(err) / np.maximum(np.abs(self.y_true), 1e-9)))
        return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def train_test_split_series(
    s: pd.Series, test_size: int = 6
) -> Tuple[pd.Series, pd.Series]:
    if len(s) <= test_size + 2:
        raise ValueError("Not enough history to create a train/test split.")
    train = s.iloc[:-test_size]
    test = s.iloc[-test_size:]
    return train, test


def forecast_naive_last_value(train: pd.Series, horizon: int) -> np.ndarray:
    return np.repeat(train.iloc[-1], horizon)


def forecast_seasonal_naive(train: pd.Series, horizon: int, season_length: int = 12) -> np.ndarray:
    # repeats last season
    if len(train) < season_length:
        return forecast_naive_last_value(train, horizon)
    last_season = train.iloc[-season_length:].to_numpy()
    reps = int(np.ceil(horizon / season_length))
    return np.tile(last_season, reps)[:horizon]


def forecast_moving_average(train: pd.Series, horizon: int, window: int = 3) -> np.ndarray:
    w = min(window, len(train))
    val = float(train.iloc[-w:].mean())
    return np.repeat(val, horizon)


def run_baselines(mrr_series: pd.Series, test_size: int = 6) -> pd.DataFrame:
    train, test = train_test_split_series(mrr_series, test_size=test_size)
    horizon = len(test)

    results = [
        ForecastResult("naive_last", test.to_numpy(), forecast_naive_last_value(train, horizon)),
        ForecastResult("seasonal_naive_12", test.to_numpy(), forecast_seasonal_naive(train, horizon, 12)),
        ForecastResult("moving_avg_3", test.to_numpy(), forecast_moving_average(train, horizon, 3)),
    ]

    rows = []
    for r in results:
        row = {"model": r.name}
        row.update(r.metrics())
        rows.append(row)

    return pd.DataFrame(rows).sort_values("RMSE")
from sklearn.linear_model import LinearRegression


def forecast_with_lags(series: pd.Series, test_size: int = 6, n_lags: int = 3):
    df = pd.DataFrame({"y": series})
    df = df.sort_index()

    # Create lag features
    for lag in range(1, n_lags + 1):
        df[f"lag_{lag}"] = df["y"].shift(lag)

    df = df.dropna()

    train = df.iloc[:-test_size]
    test = df.iloc[-test_size:]

    X_train = train.drop(columns="y")
    y_train = train["y"]

    X_test = test.drop(columns="y")
    y_test = test["y"]

    model = LinearRegression()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    mae = float(np.mean(np.abs(y_test - preds)))
    rmse = float(np.sqrt(np.mean((y_test - preds) ** 2)))
    mape = float(np.mean(np.abs((y_test - preds) / y_test)))

    return {
        "model": f"linear_lag_{n_lags}",
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "y_true": y_test.values,
        "y_pred": preds,
    }
