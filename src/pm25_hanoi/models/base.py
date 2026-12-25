"""Giao diện chuẩn hóa cho mọi họ mô hình dự báo (Baselines, GBDT, Linear/MLP, Deep, Foundation)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from pm25_hanoi.features.pipeline import SplitBundle


@dataclass
class ForecastOutput:
    """Kết quả dự báo thống nhất cho đánh giá đa trục & lưu trữ thực nghiệm."""

    origins: pd.DatetimeIndex
    y_pred: np.ndarray  # shape: (N_origins, H)
    quantiles: dict[float, np.ndarray] = field(default_factory=dict)
    train_time_s: float = 0.0
    infer_latency_ms: float = 0.0
    peak_vram_mb: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseForecaster(ABC):
    """Lớp cơ sở thống nhất để đảm bảo so sánh công bằng tuyệt đối giữa các họ mô hình."""

    name: str = "base"
    family: str = "unknown"
    supports_quantiles: bool = False
    supports_known_future: bool = False

    def __init__(self, horizon: int = 24, seed: int = 42, **kwargs: Any) -> None:
        self.horizon = int(horizon)
        self.seed = int(seed)
        self.params = dict(kwargs)

    @abstractmethod
    def fit(
        self,
        bundle: SplitBundle,
        train_origins: pd.DatetimeIndex,
        val_origins: pd.DatetimeIndex | None = None,
    ) -> BaseForecaster:
        """Huấn luyện mô hình chỉ trên `train_origins` (và tùy chọn early-stopping trên `val_origins`)."""

    @abstractmethod
    def predict(
        self,
        bundle: SplitBundle,
        origins: pd.DatetimeIndex,
    ) -> ForecastOutput:
        """Sinh dự báo đa bước `(len(origins), horizon)` tại các mốc gốc `origins`."""
