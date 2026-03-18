"""
Forecasting baselines and supervised lag-regression model.

All models share a common ForecastResult interface and are evaluated
on a held-out test window using MAE, RMSE, and MAPE.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ForecastResult:
    name: str
    y_true: np.ndarray
    y_pred: np.ndarray

    def metrics(self) -> Dict[str, float]:
        err = self.y_true - self.y_pred
        mask = np.abs(self.y_true) > 1e-9          # avoid /0 in MAPE
        mae  = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mape = float(np.mean(np.abs(err[mask]) / np.abs(self.y_true[mask]))) if mask.any() else float("nan")
        return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def train_test_split_series(
    s: pd.Series, test_size: int = 6
) -> Tuple[pd.Series, pd.Series]:
    if len(s) <= test_size + 2:
        raise ValueError(
            f"Series length {len(s)} is too short for test_size={test_size}. "
            "Need at least test_size + 3 observations."
        )
    return s.iloc[:-test_size], s.iloc[-test_size:]


# ---------------------------------------------------------------------------
# Baseline models
# ---------------------------------------------------------------------------

def forecast_naive_last_value(train: pd.Series, horizon: int) -> np.ndarray:
    """Persistence (random-walk) forecast: repeat last observed value."""
    return np.repeat(float(train.iloc[-1]), horizon)


def forecast_seasonal_naive(
    train: pd.Series, horizon: int, season_length: int = 12
) -> np.ndarray:
    """Repeat the last complete season."""
    if len(train) < season_length:
        logger.warning(
            "train length %d < season_length %d; falling back to naive.",
            len(train), season_length,
        )
        return forecast_naive_last_value(train, horizon)
    last_season = train.iloc[-season_length:].to_numpy()
    reps = int(np.ceil(horizon / season_length))
    return np.tile(last_season, reps)[:horizon]


def forecast_moving_average(
    train: pd.Series, horizon: int, window: int = 3
) -> np.ndarray:
    """Repeat the rolling-window mean."""
    w = min(window, len(train))
    return np.repeat(float(train.iloc[-w:].mean()), horizon)


# ---------------------------------------------------------------------------
# Supervised lag-regression model (Ridge instead of plain OLS for stability)
# ---------------------------------------------------------------------------

def _build_lag_features(series: pd.Series, n_lags: int) -> pd.DataFrame:
    df = pd.DataFrame({"y": series})
    for lag in range(1, n_lags + 1):
        df[f"lag_{lag}"] = df["y"].shift(lag)
    return df.dropna()


def forecast_with_lags(
    series: pd.Series,
    test_size: int = 6,
    n_lags: int = 3,
    alpha: float = 1.0,
) -> Dict:
    """
    Supervised autoregressive model.

    Converts the time series into a tabular dataset of lag features,
    fits a Ridge regressor on the training window, and evaluates on
    the held-out test window.

    Parameters
    ----------
    series : pd.Series
        Monthly MRR time series (sorted, no gaps).
    test_size : int
        Number of months held out for evaluation.
    n_lags : int
        Number of autoregressive lag features.
    alpha : float
        Ridge regularisation strength.
    """
    df = _build_lag_features(series.sort_index(), n_lags)

    train = df.iloc[:-test_size]
    test  = df.iloc[-test_size:]

    X_train, y_train = train.drop(columns="y"), train["y"]
    X_test,  y_test  = test.drop(columns="y"),  test["y"]

    model = Ridge(alpha=alpha)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    result = ForecastResult(
        name=f"ridge_lag_{n_lags}",
        y_true=y_test.to_numpy(),
        y_pred=preds,
    )
    metrics = result.metrics()
    logger.info("ridge_lag_%d → RMSE=%.0f  MAE=%.0f  MAPE=%.2f%%",
                n_lags, metrics["RMSE"], metrics["MAE"], metrics["MAPE"] * 100)

    return {"model": result.name, **metrics, "y_true": result.y_true, "y_pred": preds}


# ---------------------------------------------------------------------------
# ARIMA(1,1,1) via statsmodels — stronger seasonal baseline
# ---------------------------------------------------------------------------

def forecast_arima(
    series: pd.Series,
    test_size: int = 6,
    order: Tuple[int, int, int] = (1, 1, 1),
) -> Dict:
    """
    ARIMA model via statsmodels.

    Falls back gracefully if statsmodels is not installed, returning NaN
    metrics so the pipeline can still run without the optional dependency.
    """
    try:
        from statsmodels.tsa.arima.model import ARIMA  # optional dep
    except ImportError:
        logger.warning("statsmodels not installed — skipping ARIMA model.")
        nan = float("nan")
        return {"model": "arima_111", "MAE": nan, "RMSE": nan, "MAPE": nan,
                "y_true": np.array([]), "y_pred": np.array([])}

    train, test = train_test_split_series(series, test_size=test_size)
    fit = ARIMA(train, order=order).fit()
    preds = fit.forecast(steps=len(test)).to_numpy()

    result = ForecastResult(
        name=f"arima_{order[0]}{order[1]}{order[2]}",
        y_true=test.to_numpy(),
        y_pred=preds,
    )
    metrics = result.metrics()
    logger.info("arima_%d%d%d → RMSE=%.0f  MAE=%.0f  MAPE=%.2f%%",
                *order, metrics["RMSE"], metrics["MAE"], metrics["MAPE"] * 100)
    return {"model": result.name, **metrics, "y_true": result.y_true, "y_pred": preds}


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------

def run_baselines(mrr_series: pd.Series, test_size: int = 6) -> pd.DataFrame:
    """
    Evaluate all baseline models against a common holdout window.

    Returns a DataFrame sorted by RMSE (ascending), ready for export.
    """
    train, test = train_test_split_series(mrr_series, test_size=test_size)
    horizon = len(test)
    y_test  = test.to_numpy()

    candidates: List[ForecastResult] = [
        ForecastResult("naive_last",       y_test, forecast_naive_last_value(train, horizon)),
        ForecastResult("seasonal_naive_12",y_test, forecast_seasonal_naive(train, horizon, 12)),
        ForecastResult("moving_avg_3",     y_test, forecast_moving_average(train, horizon, 3)),
    ]

    rows = [{"model": r.name, **r.metrics()} for r in candidates]
    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)