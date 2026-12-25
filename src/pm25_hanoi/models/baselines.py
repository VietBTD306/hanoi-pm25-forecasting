"""Nhóm 1 — Mô hình cơ sở (Baselines): Seasonal Naive & Dynamic Harmonic SARIMAX."""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from pm25_hanoi.features.pipeline import SplitBundle
from pm25_hanoi.models.base import BaseForecaster, ForecastOutput


class NaiveForecaster(BaseForecaster):
    """
    Mô hình cơ sở Naive (Persistence):
    Dự báo mọi bước tương lai t+h bằng chính giá trị quan trắc gần nhất tại mốc t:
      y_hat(t + h) = y(t),  h = 1..H.
    100% nhân quả, không cần huấn luyện.
    """

    name = "naive_persistence"
    family = "baseline"
    supports_quantiles = False
    supports_known_future = False

    def fit(
        self,
        bundle: SplitBundle,
        train_origins: pd.DatetimeIndex,
        val_origins: pd.DatetimeIndex | None = None,
    ) -> NaiveForecaster:
        return self

    def predict(self, bundle: SplitBundle, origins: pd.DatetimeIndex) -> ForecastOutput:
        t0 = time.perf_counter()
        target_series = bundle.imputed_df["pm2_5"]
        y_t = target_series.loc[origins].to_numpy(dtype=np.float64)
        preds = np.repeat(y_t[:, None], self.horizon, axis=1)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(origins))
        return ForecastOutput(
            origins=origins,
            y_pred=preds,
            train_time_s=0.0,
            infer_latency_ms=elapsed_ms,
        )


class MovingAverageForecaster(BaseForecaster):
    """
    Mô hình Trung bình trượt nhân quả (Causal Moving Average):
    Dự báo mọi bước t+h bằng trung bình cộng W giờ quá khứ gần nhất [t - W + 1, t]:
      y_hat(t + h) = (1/W) * sum_{j=0}^{W-1} y(t - j).
    """

    name = "moving_average_24h"
    family = "baseline"
    supports_quantiles = False
    supports_known_future = False

    def __init__(self, horizon: int = 24, window: int = 24, seed: int = 42, **kwargs: Any) -> None:
        super().__init__(horizon=horizon, seed=seed, **kwargs)
        self.window = int(window)
        self.name = f"moving_average_{self.window}h"

    def fit(
        self,
        bundle: SplitBundle,
        train_origins: pd.DatetimeIndex,
        val_origins: pd.DatetimeIndex | None = None,
    ) -> MovingAverageForecaster:
        return self

    def predict(self, bundle: SplitBundle, origins: pd.DatetimeIndex) -> ForecastOutput:
        t0 = time.perf_counter()
        target_series = bundle.imputed_df["pm2_5"]
        ma_series = target_series.rolling(window=self.window, min_periods=1).mean()
        y_ma = ma_series.loc[origins].to_numpy(dtype=np.float64)
        preds = np.repeat(y_ma[:, None], self.horizon, axis=1)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(origins))
        return ForecastOutput(
            origins=origins,
            y_pred=preds,
            train_time_s=0.0,
            infer_latency_ms=elapsed_ms,
        )


class SeasonalNaiveForecaster(BaseForecaster):
    """
    Mốc sàn bắt buộc (Seasonal Naive):
    Tại mốc origin t, dự báo bước t+h bằng giá trị gần nhất cùng pha chu kỳ m (mặc định m=24h):
      y_hat(t + h) = y(t + h - k*m) với k nhỏ nhất sao cho t + h - k*m <= t.
    100% nhân quả, không cần huấn luyện.
    """

    name = "seasonal_naive_24h"
    family = "baseline"
    supports_quantiles = False
    supports_known_future = False

    def __init__(self, horizon: int = 24, season_period: int = 24, seed: int = 42, **kwargs: Any) -> None:
        super().__init__(horizon=horizon, seed=seed, **kwargs)
        self.season_period = int(season_period)
        self.name = f"seasonal_naive_{self.season_period}h"

    def fit(
        self,
        bundle: SplitBundle,
        train_origins: pd.DatetimeIndex,
        val_origins: pd.DatetimeIndex | None = None,
    ) -> SeasonalNaiveForecaster:
        return self

    def predict(self, bundle: SplitBundle, origins: pd.DatetimeIndex) -> ForecastOutput:
        t0 = time.perf_counter()
        target_series = bundle.imputed_df["pm2_5"]
        idx_map = pd.Series(np.arange(len(target_series)), index=target_series.index)
        origin_pos = idx_map.loc[origins].to_numpy(dtype=np.int64)
        vals = target_series.to_numpy(dtype=np.float64)

        preds = np.empty((len(origins), self.horizon), dtype=np.float64)
        m = self.season_period
        for h in range(1, self.horizon + 1):
            # k nhỏ nhất sao cho h - k*m <= 0  <=>  k = ceil(h / m)
            k = (h + m - 1) // m
            shift = h - k * m  # luôn <= 0 (nhân quả 100%)
            preds[:, h - 1] = vals[origin_pos + shift]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(origins))
        return ForecastOutput(
            origins=origins,
            y_pred=preds,
            train_time_s=0.0,
            infer_latency_ms=elapsed_ms,
        )


class DynamicHarmonicSARIMAX(BaseForecaster):
    """
    SARIMAX kết hợp sóng hài Fourier ngày/năm + ngoại sinh khí tượng (Past-only tại gốc).
    Sử dụng Kalman filter `.apply()` / `.extend()` để cập nhật trạng thái nhân quả trên tập đánh giá.
    """

    name = "sarimax_harmonic"
    family = "baseline"
    supports_quantiles = True
    supports_known_future = False

    def __init__(
        self,
        horizon: int = 24,
        order: tuple[int, int, int] = (2, 0, 1),
        max_train_hours: int = 24 * 120,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(horizon=horizon, seed=seed, **kwargs)
        self.order = order
        self.max_train_hours = int(max_train_hours)
        self._res: Any = None
        self._exog_cols: list[str] = []
        self._train_time_s: float = 0.0

    @staticmethod
    def _build_fourier_exog(index: pd.DatetimeIndex) -> pd.DataFrame:
        hour = index.hour.to_numpy(dtype=np.float64)
        doy = index.dayofyear.to_numpy(dtype=np.float64)
        data: dict[str, np.ndarray] = {}
        for k in (1, 2):
            data[f"sin_d{k}"] = np.sin(2.0 * np.pi * k * hour / 24.0)
            data[f"cos_d{k}"] = np.cos(2.0 * np.pi * k * hour / 24.0)
        data["sin_y1"] = np.sin(2.0 * np.pi * doy / 365.25)
        data["cos_y1"] = np.cos(2.0 * np.pi * doy / 365.25)
        return pd.DataFrame(data, index=index)

    def fit(
        self,
        bundle: SplitBundle,
        train_origins: pd.DatetimeIndex,
        val_origins: pd.DatetimeIndex | None = None,
    ) -> DynamicHarmonicSARIMAX:
        t0 = time.perf_counter()
        train_end = train_origins.max()
        series = bundle.imputed_df.loc[:train_end, "pm2_5"]
        if len(series) > self.max_train_hours:
            series = series.iloc[-self.max_train_hours :]
        exog = self._build_fourier_exog(series.index)
        self._exog_cols = list(exog.columns)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(
                endog=series.to_numpy(dtype=np.float64),
                exog=exog.to_numpy(dtype=np.float64),
                order=self.order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            self._res = model.fit(disp=False, maxiter=60)

        self._train_time_s = time.perf_counter() - t0
        return self

    def predict(self, bundle: SplitBundle, origins: pd.DatetimeIndex) -> ForecastOutput:
        if self._res is None:
            raise RuntimeError("Phải gọi fit() trước predict().")

        t0 = time.perf_counter()
        full_y = bundle.imputed_df["pm2_5"]
        full_exog = self._build_fourier_exog(full_y.index)

        preds = np.empty((len(origins), self.horizon), dtype=np.float64)
        q10 = np.empty_like(preds)
        q90 = np.empty_like(preds)

        # Áp bộ lọc Kalman nhân quả từng origin với cửa sổ 168h gần nhất để giữ O(1) ổn định
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i, origin in enumerate(origins):
                win_start = origin - pd.Timedelta(hours=167)
                y_hist = full_y.loc[win_start:origin].to_numpy(dtype=np.float64)
                x_hist = full_exog.loc[win_start:origin].to_numpy(dtype=np.float64)
                fut_idx = pd.date_range(origin + pd.Timedelta(hours=1), periods=self.horizon, freq="1h")
                x_fut = self._build_fourier_exog(fut_idx).to_numpy(dtype=np.float64)

                filtered = self._res.apply(endog=y_hist, exog=x_hist, refit=False)
                fc = filtered.get_forecast(steps=self.horizon, exog=x_fut)
                mean_fc = np.clip(np.asarray(fc.predicted_mean, dtype=np.float64), 0.0, None)
                ci = np.asarray(fc.conf_int(alpha=0.20), dtype=np.float64)  # 80% interval -> [P10, P90]
                preds[i] = mean_fc
                q10[i] = np.clip(ci[:, 0], 0.0, None)
                q90[i] = np.clip(ci[:, 1], 0.0, None)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(origins))
        return ForecastOutput(
            origins=origins,
            y_pred=preds,
            quantiles={0.1: q10, 0.5: preds.copy(), 0.9: q90},
            train_time_s=self._train_time_s,
            infer_latency_ms=elapsed_ms,
        )
