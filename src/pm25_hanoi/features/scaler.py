"""Bộ chuẩn hóa đặc trưng nhân quả (Causal Scaler cho Batch & Welford Running Scaler cho Online)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

BINARY_EXEMPT_SUFFIXES = ("_is_missing", "is_weekend")


class CausalFeatureScaler:
    """
    Chuẩn hóa ma trận đặc trưng dựa ĐỘC QUYỀN trên thống kê của tập Train quá khứ.
    Giữ nguyên các cột nhị phân (0/1) để không bóp méo ý nghĩa cờ báo hiệu.
    """

    def __init__(self, method: str = "standard") -> None:
        if method not in ("standard", "robust"):
            raise ValueError(f"method phải là 'standard' hoặc 'robust', nhận được: {method}")
        self.method = method
        self.scaler_: StandardScaler | RobustScaler | None = None
        self.scale_cols_: list[str] = []
        self.feature_cols_: list[str] = []
        self.is_fitted_: bool = False

    def fit(self, x_train: pd.DataFrame) -> CausalFeatureScaler:
        self.feature_cols_ = list(x_train.columns)
        self.scale_cols_ = [
            c
            for c in self.feature_cols_
            if not any(c.endswith(sfx) or c == sfx for sfx in BINARY_EXEMPT_SUFFIXES)
        ]
        self.scaler_ = RobustScaler() if self.method == "robust" else StandardScaler()
        if self.scale_cols_:
            self.scaler_.fit(x_train[self.scale_cols_].to_numpy(dtype="float64"))
        self.is_fitted_ = True
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted_ or self.scaler_ is None:
            raise RuntimeError("Phải gọi CausalFeatureScaler.fit(x_train) trước khi transform().")

        out = x[self.feature_cols_].copy()
        if self.scale_cols_:
            scaled_vals = self.scaler_.transform(out[self.scale_cols_].to_numpy(dtype="float64"))
            out.loc[:, self.scale_cols_] = scaled_vals
        return out


class OnlineRunningScaler:
    """
    Thuật toán Welford cập nhật trung bình và phương sai trực tuyến từng mẫu O(1) bộ nhớ.
    Phục vụ các mô hình Streaming thuần túy không cần giữ toàn bộ ma trận quá khứ.
    """

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps
        self.n_seen_: int = 0
        self.mean_: np.ndarray | None = None
        self.m2_: np.ndarray | None = None

    def partial_fit(self, x_batch: np.ndarray) -> OnlineRunningScaler:
        arr = np.atleast_2d(np.asarray(x_batch, dtype="float64"))
        for row in arr:
            self.n_seen_ += 1
            if self.mean_ is None or self.m2_ is None:
                self.mean_ = row.copy()
                self.m2_ = np.zeros_like(row)
            else:
                delta = row - self.mean_
                self.mean_ += delta / self.n_seen_
                delta2 = row - self.mean_
                self.m2_ += delta * delta2
        return self

    @property
    def std_(self) -> np.ndarray:
        if self.mean_ is None or self.m2_ is None:
            raise RuntimeError("OnlineRunningScaler chưa được partial_fit dữ liệu nào.")
        if self.n_seen_ < 2:
            return np.ones_like(self.mean_)
        var = self.m2_ / (self.n_seen_ - 1)
        return np.sqrt(np.maximum(var, self.eps))

    def transform(self, x_batch: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("OnlineRunningScaler chưa được partial_fit dữ liệu nào.")
        arr = np.asarray(x_batch, dtype="float64")
        return (arr - self.mean_) / self.std_
