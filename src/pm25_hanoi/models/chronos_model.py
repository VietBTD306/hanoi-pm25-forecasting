"""Nhóm 4 — Time Series Foundation Model: Chronos (Ansari et al., 2024) Zero-Shot."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from pm25_hanoi.features.pipeline import SplitBundle
from pm25_hanoi.models.base import BaseForecaster, ForecastOutput


class ChronosT5Forecaster(BaseForecaster):
    """
    Chronos (amazon/chronos-t5-tiny) Zero-Shot Probabilistic Forecaster:
    - Mean scaling + lượng tử hóa chuỗi số thực thành token rời rạc (4096 bins).
    - Kiến trúc ngôn ngữ T5 Encoder-Decoder tối ưu bằng Cross-Entropy Loss.
    - Lấy mẫu `num_samples` quỹ đạo tương lai để tính phân vị P10, P50 (median point forecast), P90.
    - Lưu ý học thuật: Chronos-T5 thuần đơn biến (univariate target-only), không dùng covariates ngoại sinh.
    """

    name = "chronos_t5_tiny"
    family = "foundation_model"
    supports_quantiles = True
    supports_known_future = False

    def __init__(
        self,
        horizon: int = 24,
        lookback: int = 168,
        model_id: str = "amazon/chronos-t5-tiny",
        num_samples: int = 20,
        batch_size: int = 32,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(horizon=horizon, seed=seed, **kwargs)
        self.lookback = int(lookback)
        self.model_id = str(model_id)
        self.num_samples = int(num_samples)
        self.batch_size = int(batch_size)
        self._pipeline: Any = None

    def fit(
        self,
        bundle: SplitBundle,
        train_origins: pd.DatetimeIndex,
        val_origins: pd.DatetimeIndex | None = None,
    ) -> ChronosT5Forecaster:
        from pathlib import Path
        from chronos import ChronosPipeline

        torch.manual_seed(self.seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        local_cache = Path("models_cache") / self.model_id.split("/")[-1]
        source = str(local_cache) if local_cache.exists() else self.model_id
        self._pipeline = ChronosPipeline.from_pretrained(
            source,
            device_map=device,
            dtype=torch.float32,
        )
        return self

    def predict(self, bundle: SplitBundle, origins: pd.DatetimeIndex) -> ForecastOutput:
        if self._pipeline is None:
            self.fit(bundle, origins)

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        t0 = time.perf_counter()

        pm25 = bundle.imputed_df["pm2_5"].to_numpy(dtype=np.float32)
        pos = bundle.imputed_df.index.get_indexer(origins)
        offsets = np.arange(-(self.lookback - 1), 1, dtype=np.int64)
        contexts = pm25[pos[:, None] + offsets[None, :]]  # (N, L)

        q10_list, q50_list, q90_list = [], [], []
        for start in range(0, len(contexts), self.batch_size):
            batch_ctx = torch.from_numpy(contexts[start : start + self.batch_size])
            # samples shape: (B, num_samples, horizon)
            samples = self._pipeline.predict(
                batch_ctx,
                prediction_length=self.horizon,
                num_samples=self.num_samples,
            ).numpy()
            samples = np.clip(samples, 0.0, None)
            q10_list.append(np.quantile(samples, 0.1, axis=1))
            q50_list.append(np.quantile(samples, 0.5, axis=1))
            q90_list.append(np.quantile(samples, 0.9, axis=1))

        q10 = np.vstack(q10_list).astype(np.float64)
        q50 = np.vstack(q50_list).astype(np.float64)
        q90 = np.vstack(q90_list).astype(np.float64)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(origins))

        return ForecastOutput(
            origins=origins,
            y_pred=q50,
            quantiles={0.1: q10, 0.5: q50, 0.9: q90},
            train_time_s=0.0,
            infer_latency_ms=elapsed_ms,
            metadata={"model_id": self.model_id, "num_samples": self.num_samples},
        )
