"""Engine nạp checkpoint (PatchTST, LightGBM, Ensemble) và phát dự báo PM2.5 Hà Nội 24h."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from pm25_hanoi.config import PROJECT_ROOT, load_base_config, load_feature_config
from pm25_hanoi.data import load_frozen_track_a
from pm25_hanoi.features.pipeline import LeakFreeFeatureStore, SplitBundle
from pm25_hanoi.models import MODEL_REGISTRY
from pm25_hanoi.models.transformers import PatchTSTForecaster

DEFAULT_CKPT_DIR = PROJECT_ROOT / "checkpoints"


def classify_aqi_pm25(pm25: float) -> dict[str, str]:
    """Phân loại nồng độ PM2.5 (µg/m³) theo 5 ngưỡng US-EPA kèm màu sắc và khuyến nghị."""
    val = float(pm25)
    if val <= 12.0:
        return {"level": "Tốt", "code": "good", "color": "#16A34A", "advice": "Không khí trong lành, phù hợp hoạt động ngoài trời."}
    if val <= 35.4:
        return {"level": "Trung bình", "code": "moderate", "color": "#CA8A04", "advice": "Chấp nhận được; nhóm quá nhạy cảm nên hạn chế vận động mạnh."}
    if val <= 55.4:
        return {"level": "Kém (Nhạy cảm)", "code": "sensitive", "color": "#EA580C", "advice": "Người già, trẻ nhỏ, người bệnh hô hấp nên giảm thời gian ngoài trời."}
    if val <= 150.4:
        return {"level": "Xấu (Có hại)", "code": "unhealthy", "color": "#DC2626", "advice": "Cảnh báo sức khỏe: đeo khẩu trang lọc bụi mịn PM2.5 và hạn chế ra ngoài."}
    return {"level": "Rất xấu / Nguy hại", "code": "very_unhealthy", "color": "#7E22CE", "advice": "Ô nhiễm cực đoan: đóng kín cửa, bật máy lọc không khí, tránh hoạt động ngoài trời."}


class HanoiPM25ServingEngine:
    """
    Quản lý vòng đời mô hình suy luận cho FastAPI & Streamlit:
    - Nạp dữ liệu Frozen Track A & dựng SplitBundle nhân quả (Past-Only).
    - Tự động nạp `lightgbm_seed42.joblib`, `patchtst_seed42.pt`, `ensemble_weights.json` từ `checkpoints/`.
    - Nếu chưa copy checkpoint từ Google Drive về máy, vẫn chạy fallback `seasonal_naive` để demo UI.
    """

    def __init__(self, ckpt_dir: Path | None = None) -> None:
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir else DEFAULT_CKPT_DIR
        self.base_cfg = load_base_config()
        self.feat_cfg = load_feature_config()
        self.horizon = int(self.base_cfg.forecast.horizon)
        self.lookback = int(self.base_cfg.forecast.lookback_hours)

        obs_df, _ = load_frozen_track_a(verify_checksum=True)
        self.store = LeakFreeFeatureStore(self.base_cfg, self.feat_cfg)
        self.bundle: SplitBundle = self.store.build_splits(
            obs_df,
            train_end=self.base_cfg.splits.train_end,
            val_end=self.base_cfg.splits.val_end,
            sequence_lookback=self.lookback,
            horizon=self.horizon,
            weather_forecasts_df=None,
            include_future_weather=False,
        )

        self._models: dict[str, Any] = {}
        self.ensemble_weights: dict[str, float] = {"w_lightgbm": 0.5, "w_patchtst": 0.5}
        self._load_available_models()

    def _load_available_models(self) -> None:
        # Luôn có Seasonal Naive làm mốc đối chứng
        snaive = MODEL_REGISTRY["seasonal_naive"](horizon=self.horizon, season_period=24, seed=42)
        snaive.fit(self.bundle, train_origins=self.bundle.train_origins)
        self._models["seasonal_naive"] = snaive

        # Nạp LightGBM checkpoint nếu có
        lgb_path = self.ckpt_dir / "lightgbm_seed42.joblib"
        if lgb_path.exists():
            self._models["lightgbm"] = joblib.load(lgb_path)

        # Nạp PatchTST checkpoint nếu có
        pt_path = self.ckpt_dir / "patchtst_seed42.pt"
        if pt_path.exists():
            state = torch.load(pt_path, map_location="cpu", weights_only=False)
            pt = PatchTSTForecaster(
                horizon=self.horizon,
                lookback=int(state.get("lookback", self.lookback)),
                patch_len=16,
                stride=8,
                d_model=64,
                n_heads=4,
                n_layers=2,
                dropout=0.1,
                seed=int(state.get("seed", 42)),
            )
            pt.device = torch.device("cpu")
            pt._target_mean = float(state["target_mean"])
            pt._target_std = float(state["target_std"])
            pt._net = pt._build_net(num_vars=self.bundle.seq_frame_scaled.shape[1]).to(pt.device)
            pt._net.load_state_dict(state["state_dict"])
            pt._net.eval()
            self._models["patchtst"] = pt

        # Nạp trọng số Ensemble nếu có
        ens_w_path = self.ckpt_dir / "ensemble_weights.json"
        if ens_w_path.exists():
            data = json.loads(ens_w_path.read_text(encoding="utf-8"))
            self.ensemble_weights = {
                "w_lightgbm": float(data.get("w_lightgbm", 0.5)),
                "w_patchtst": float(data.get("w_patchtst", 0.5)),
            }

    @property
    def available_models(self) -> list[str]:
        names = list(self._models.keys())
        if "lightgbm" in self._models and "patchtst" in self._models:
            names.insert(0, "ensemble")
        return names

    def get_highlight_origins(self) -> list[dict[str, Any]]:
        """Trả về một số mốc tiêu biểu trên tập Test 12 tháng (đỉnh ô nhiễm, ngày sạch, đầu mùa Đông)."""
        te = self.bundle.test_origins
        y_te = self.bundle.y_targets.loc[te].to_numpy(dtype=np.float64)
        peaks = y_te.max(axis=1)
        idx_max = int(np.argmax(peaks))
        idx_min = int(np.argmin(peaks))
        winter_mask = te.month.isin([12, 1])
        idx_winter = int(np.argmax(np.where(winter_mask, peaks, -1.0)))
        return [
            {"label": f"Đỉnh ô nhiễm lớn nhất ({peaks[idx_max]:.1f} µg/m³)", "origin_time": str(te[idx_max])},
            {"label": f"Đợt nghịch nhiệt mùa Đông ({peaks[idx_winter]:.1f} µg/m³)", "origin_time": str(te[idx_winter])},
            {"label": f"Ngày không khí sạch ({peaks[idx_min]:.1f} µg/m³)", "origin_time": str(te[idx_min])},
            {"label": "Mốc cuối cùng của tập Test", "origin_time": str(te[-1])},
        ]

    def resolve_origin(self, origin_time: str | None) -> pd.Timestamp:
        te = self.bundle.test_origins
        if not origin_time:
            return pd.Timestamp(te[-1])
        ts = pd.Timestamp(origin_time)
        if ts in self.bundle.y_targets.index:
            return ts
        # Khớp mốc hợp lệ gần nhất
        pos = int(np.argmin(np.abs((self.bundle.y_targets.index - ts).total_seconds())))
        return pd.Timestamp(self.bundle.y_targets.index[pos])

    def predict_at_origin(
        self,
        origin_time: str | None = None,
        model_name: str = "ensemble",
    ) -> dict[str, Any]:
        origin = self.resolve_origin(origin_time)
        origins_idx = pd.DatetimeIndex([origin])

        chosen = model_name.lower().strip()
        if chosen == "ensemble" and not ("lightgbm" in self._models and "patchtst" in self._models):
            chosen = "patchtst" if "patchtst" in self._models else ("lightgbm" if "lightgbm" in self._models else "seasonal_naive")
        elif chosen != "ensemble" and chosen not in self._models:
            chosen = self.available_models[0]

        q10_arr: np.ndarray | None = None
        q90_arr: np.ndarray | None = None

        if chosen == "ensemble":
            w_lgb = self.ensemble_weights["w_lightgbm"]
            w_pt = self.ensemble_weights["w_patchtst"]
            out_lgb = self._models["lightgbm"].predict(self.bundle, origins=origins_idx)
            out_pt = self._models["patchtst"].predict(self.bundle, origins=origins_idx)
            y_pred = np.clip(w_lgb * out_lgb.y_pred[0] + w_pt * out_pt.y_pred[0], 0.0, None)
            if 0.1 in out_lgb.quantiles and 0.9 in out_lgb.quantiles:
                delta = y_pred - out_lgb.y_pred[0]
                q10_arr = np.clip(out_lgb.quantiles[0.1][0] + delta, 0.0, None)
                q90_arr = np.clip(out_lgb.quantiles[0.9][0] + delta, 0.0, None)
        else:
            out = self._models[chosen].predict(self.bundle, origins=origins_idx)
            y_pred = np.clip(out.y_pred[0], 0.0, None)
            if 0.1 in out.quantiles and 0.9 in out.quantiles:
                q10_arr = np.clip(out.quantiles[0.1][0], 0.0, None)
                q90_arr = np.clip(out.quantiles[0.9][0], 0.0, None)

        actual_arr = (
            self.bundle.y_targets.loc[origin].to_numpy(dtype=np.float64)
            if origin in self.bundle.y_targets.index
            else None
        )

        # Lấy 48h lịch sử gần nhất để vẽ đồ thị nối mạch
        hist_start = origin - pd.Timedelta(hours=47)
        hist_slice = self.bundle.imputed_df.loc[hist_start:origin, "pm2_5"]
        history_48h = [
            {"timestamp": str(ts), "pm2_5": round(float(val), 2)}
            for ts, val in hist_slice.items()
        ]

        forecast_24h: list[dict[str, Any]] = []
        for h in range(1, self.horizon + 1):
            ts_fut = origin + pd.Timedelta(hours=h)
            pred_val = float(y_pred[h - 1])
            aqi = classify_aqi_pm25(pred_val)
            row: dict[str, Any] = {
                "horizon_h": h,
                "timestamp": str(ts_fut),
                "pred": round(pred_val, 2),
                "q10": round(float(q10_arr[h - 1]), 2) if q10_arr is not None else None,
                "q90": round(float(q90_arr[h - 1]), 2) if q90_arr is not None else None,
                "actual": round(float(actual_arr[h - 1]), 2) if actual_arr is not None else None,
                "aqi_level": aqi["level"],
                "aqi_color": aqi["color"],
            }
            forecast_24h.append(row)

        peak_idx = int(np.argmax(y_pred))
        peak_val = float(y_pred[peak_idx])
        peak_aqi = classify_aqi_pm25(peak_val)
        mae_24h = (
            round(float(np.mean(np.abs(actual_arr - y_pred))), 2)
            if actual_arr is not None
            else None
        )

        return {
            "origin_time": str(origin),
            "model_used": chosen,
            "available_models": self.available_models,
            "ensemble_weights": self.ensemble_weights,
            "checkpoints_loaded": {
                "lightgbm": "lightgbm" in self._models,
                "patchtst": "patchtst" in self._models,
            },
            "history_48h": history_48h,
            "forecast_24h": forecast_24h,
            "summary": {
                "current_pm25": round(float(hist_slice.iloc[-1]), 2),
                "peak_pm25": round(peak_val, 2),
                "peak_horizon_h": peak_idx + 1,
                "peak_timestamp": str(origin + pd.Timedelta(hours=peak_idx + 1)),
                "peak_aqi": peak_aqi,
                "alert_unhealthy": peak_val >= 55.4,
                "mae_24h": mae_24h,
            },
        }
