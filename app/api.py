"""FastAPI Backend phục vụ dự báo PM2.5 Hà Nội trước 24 giờ (Ensemble LightGBM + PatchTST)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from pm25_hanoi.config import EXPERIMENTS_DIR
from pm25_hanoi.serving.predictor import HanoiPM25ServingEngine

app = FastAPI(
    title="Hanoi PM2.5 24h Forecasting API",
    version="1.0.0",
    description="API dự báo nồng độ bụi mịn PM2.5 Hà Nội trước 24 giờ kèm khoảng tin cậy [P10–P90] và cảnh báo AQI.",
)


class PredictRequest(BaseModel):
    origin_time: str | None = Field(
        default=None,
        description="Mốc thời gian phát dự báo (YYYY-MM-DD HH:MM:SS). Bỏ trống để lấy mốc cuối tập Test.",
    )
    model_name: str = Field(
        default="ensemble",
        description="Tên mô hình: ensemble | lightgbm | patchtst | seasonal_naive",
    )


@lru_cache(maxsize=1)
def get_engine() -> HanoiPM25ServingEngine:
    return HanoiPM25ServingEngine()


@app.get("/health")
def health() -> dict[str, Any]:
    eng = get_engine()
    return {
        "status": "ok",
        "available_models": eng.available_models,
        "ensemble_weights": eng.ensemble_weights,
        "checkpoint_dir": str(eng.ckpt_dir),
    }


@app.get("/origins/highlights")
def highlight_origins() -> list[dict[str, Any]]:
    return get_engine().get_highlight_origins()


@app.get("/metrics")
def benchmark_metrics() -> list[dict[str, Any]]:
    candidates = [
        EXPERIMENTS_DIR / "colab_artifacts" / "leaderboard_live_stride1.csv",
        EXPERIMENTS_DIR / "results" / "past_only_h24" / "leaderboard.csv",
    ]
    for path in candidates:
        if path.exists():
            return pd.read_csv(path).fillna("").to_dict(orient="records")
    return []


@app.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    return get_engine().predict_at_origin(origin_time=req.origin_time, model_name=req.model_name)
