"""Nhóm 2 — Tabular ML (GBDT): LightGBM & CatBoost (Direct Multi-Horizon + Quantile)."""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
import pandas as pd

from pm25_hanoi.features.pipeline import SplitBundle
from pm25_hanoi.models.base import BaseForecaster, ForecastOutput


class LightGBMDirectForecaster(BaseForecaster):
    """LightGBM Direct Multi-Horizon (1 mô hình/bước dự báo) hỗ trợ cả Point & Quantile [0.1, 0.5, 0.9]."""

    name = "lightgbm_direct"
    family = "gbdt"
    supports_quantiles = True
    supports_known_future = True

    def __init__(
        self,
        horizon: int = 24,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        n_estimators: int = 400,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(horizon=horizon, seed=seed, **kwargs)
        self.quantiles = tuple(float(q) for q in quantiles)
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.num_leaves = int(num_leaves)
        self._point_models: list[Any] = []
        self._quantile_models: dict[float, list[Any]] = {}
        self._train_time_s: float = 0.0

    def fit(
        self,
        bundle: SplitBundle,
        train_origins: pd.DatetimeIndex,
        val_origins: pd.DatetimeIndex | None = None,
    ) -> LightGBMDirectForecaster:
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError(
                "Chưa cài lightgbm. Chạy `uv sync --extra ml` hoặc `pip install lightgbm`."
            ) from exc

        t0 = time.perf_counter()
        x_tr = bundle.x_tab_raw.loc[train_origins].to_numpy(dtype=np.float32)
        y_tr = bundle.y_targets.loc[train_origins].to_numpy(dtype=np.float32)

        x_va = bundle.x_tab_raw.loc[val_origins].to_numpy(dtype=np.float32) if val_origins is not None and len(val_origins) > 0 else None
        y_va = bundle.y_targets.loc[val_origins].to_numpy(dtype=np.float32) if val_origins is not None and len(val_origins) > 0 else None

        self._point_models = []
        self._quantile_models = {q: [] for q in self.quantiles}

        base_params: dict[str, Any] = {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": self.seed,
            "n_jobs": -1,
            "verbosity": -1,
        }
        callbacks = [lgb.early_stopping(stopping_rounds=30, verbose=False)] if x_va is not None else None

        for h in range(self.horizon):
            model = lgb.LGBMRegressor(objective="regression", **base_params)
            if x_va is not None and y_va is not None:
                model.fit(x_tr, y_tr[:, h], eval_set=[(x_va, y_va[:, h])], callbacks=callbacks)
            else:
                model.fit(x_tr, y_tr[:, h])
            self._point_models.append(model)

            for q in self.quantiles:
                qm = lgb.LGBMRegressor(objective="quantile", alpha=q, **base_params)
                if x_va is not None and y_va is not None:
                    qm.fit(x_tr, y_tr[:, h], eval_set=[(x_va, y_va[:, h])], callbacks=callbacks)
                else:
                    qm.fit(x_tr, y_tr[:, h])
                self._quantile_models[q].append(qm)

        self._train_time_s = time.perf_counter() - t0
        return self

    def predict(self, bundle: SplitBundle, origins: pd.DatetimeIndex) -> ForecastOutput:
        if not self._point_models:
            raise RuntimeError("Phải gọi fit() trước predict().")

        t0 = time.perf_counter()
        x = bundle.x_tab_raw.loc[origins].to_numpy(dtype=np.float32)
        preds = np.column_stack([np.clip(m.predict(x), 0.0, None) for m in self._point_models])

        q_out: dict[float, np.ndarray] = {}
        for q, models in self._quantile_models.items():
            q_out[q] = np.column_stack([np.clip(m.predict(x), 0.0, None) for m in models])

        # Đảm bảo tính đơn điệu phân vị (non-crossing quantiles): P10 <= P50 <= P90
        if len(q_out) >= 2:
            sorted_qs = sorted(q_out.keys())
            stacked = np.sort(np.stack([q_out[q] for q in sorted_qs], axis=0), axis=0)
            for idx, q in enumerate(sorted_qs):
                q_out[q] = stacked[idx]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(origins))
        return ForecastOutput(
            origins=origins,
            y_pred=preds,
            quantiles=q_out,
            train_time_s=self._train_time_s,
            infer_latency_ms=elapsed_ms,
        )


class CatBoostDirectForecaster(BaseForecaster):
    """CatBoost Direct Multi-Horizon (Point + MultiQuantile) cho dữ liệu bảng giàu biến khí tượng."""

    name = "catboost_direct"
    family = "gbdt"
    supports_quantiles = True
    supports_known_future = True

    def __init__(
        self,
        horizon: int = 24,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        iterations: int = 500,
        learning_rate: float = 0.05,
        depth: int = 6,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(horizon=horizon, seed=seed, **kwargs)
        self.quantiles = tuple(float(q) for q in quantiles)
        self.iterations = int(iterations)
        self.learning_rate = float(learning_rate)
        self.depth = int(depth)
        self._point_models: list[Any] = []
        self._quantile_models: list[Any] = []
        self._train_time_s: float = 0.0

    def fit(
        self,
        bundle: SplitBundle,
        train_origins: pd.DatetimeIndex,
        val_origins: pd.DatetimeIndex | None = None,
    ) -> CatBoostDirectForecaster:
        try:
            from catboost import CatBoostRegressor
        except ImportError as exc:
            raise ImportError(
                "Chưa cài catboost. Chạy `uv sync --extra ml` hoặc `pip install catboost`."
            ) from exc

        t0 = time.perf_counter()
        x_tr = bundle.x_tab_raw.loc[train_origins].to_numpy(dtype=np.float32)
        y_tr = bundle.y_targets.loc[train_origins].to_numpy(dtype=np.float32)
        x_va = bundle.x_tab_raw.loc[val_origins].to_numpy(dtype=np.float32) if val_origins is not None and len(val_origins) > 0 else None
        y_va = bundle.y_targets.loc[val_origins].to_numpy(dtype=np.float32) if val_origins is not None and len(val_origins) > 0 else None

        alpha_str = ",".join(str(q) for q in self.quantiles)
        self._point_models = []
        self._quantile_models = []

        for h in range(self.horizon):
            pm = CatBoostRegressor(
                loss_function="RMSE",
                iterations=self.iterations,
                learning_rate=self.learning_rate,
                depth=self.depth,
                random_seed=self.seed,
                verbose=False,
            )
            if x_va is not None and y_va is not None:
                pm.fit(x_tr, y_tr[:, h], eval_set=(x_va, y_va[:, h]), early_stopping_rounds=30)
            else:
                pm.fit(x_tr, y_tr[:, h])
            self._point_models.append(pm)

            qm = CatBoostRegressor(
                loss_function=f"MultiQuantile:alpha={alpha_str}",
                iterations=self.iterations,
                learning_rate=self.learning_rate,
                depth=self.depth,
                random_seed=self.seed,
                verbose=False,
            )
            if x_va is not None and y_va is not None:
                qm.fit(x_tr, y_tr[:, h], eval_set=(x_va, y_va[:, h]), early_stopping_rounds=30)
            else:
                qm.fit(x_tr, y_tr[:, h])
            self._quantile_models.append(qm)

        self._train_time_s = time.perf_counter() - t0
        return self

    def predict(self, bundle: SplitBundle, origins: pd.DatetimeIndex) -> ForecastOutput:
        if not self._point_models:
            raise RuntimeError("Phải gọi fit() trước predict().")

        t0 = time.perf_counter()
        x = bundle.x_tab_raw.loc[origins].to_numpy(dtype=np.float32)
        preds = np.column_stack([np.clip(m.predict(x), 0.0, None) for m in self._point_models])

        q_arrays = [np.clip(m.predict(x), 0.0, None) for m in self._quantile_models]
        q_out: dict[float, np.ndarray] = {}
        for qi, q in enumerate(self.quantiles):
            q_out[q] = np.column_stack([arr[:, qi] for arr in q_arrays])

        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(origins))
        return ForecastOutput(
            origins=origins,
            y_pred=preds,
            quantiles=q_out,
            train_time_s=self._train_time_s,
            infer_latency_ms=elapsed_ms,
        )
