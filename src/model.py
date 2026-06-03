import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error, mean_absolute_error
from loguru import logger


class TimeSeriesTool:
    def __init__(self):
        self.model = None
        self.fitted_ = None
        self.forecast_ = None
        self.metrics_: dict = {}

    def fit_arima(self, series, order=(1, 1, 1)):
        self.model = ARIMA(series, order=order)
        self.fitted_ = self.model.fit()
        logger.info(f"ARIMA{order} fitted: AIC={self.fitted_.aic:.2f}")
        return self

    def fit_ets(self, series, seasonal_periods=None, trend="add"):
        self.model = ExponentialSmoothing(
            series, trend=trend,
            seasonal="add" if seasonal_periods else None,
            seasonal_periods=seasonal_periods,
        )
        self.fitted_ = self.model.fit()
        logger.info("ETS model fitted")
        return self

    def forecast(self, steps=10):
        self.forecast_ = self.fitted_.forecast(steps)
        return self.forecast_

    def evaluate(self, y_true, y_pred):
        self.metrics_ = {
            "mse": float(mean_squared_error(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
        }
        return self.metrics_

    def generate_sample_data(self, n=200):
        t = np.arange(n)
        trend = 0.05 * t
        seasonal = 10 * np.sin(2 * np.pi * t / 50)
        noise = np.random.default_rng(42).normal(0, 2, n)
        return trend + seasonal + noise
