"""Quản lý cấu hình thực nghiệm nghiên cứu từ thư mục configs/*.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"


class StationConfig(BaseModel):
    id: str
    name: str
    latitude: float
    longitude: float
    timezone: str = "Asia/Ho_Chi_Minh"


class ForecastConfig(BaseModel):
    horizon: int = 24
    extended_horizon: int = 72
    lookback_hours: int = 168
    key_horizons: list[int] = Field(default_factory=lambda: [1, 6, 12, 24])
    extended_key_horizons: list[int] = Field(default_factory=lambda: [1, 6, 12, 24, 48, 72])

    daily_horizon: int = 7
    daily_extended_horizon: int = 14
    daily_lookback_days: int = 60
    daily_key_horizons: list[int] = Field(default_factory=lambda: [1, 3, 7])
    daily_extended_key_horizons: list[int] = Field(default_factory=lambda: [1, 3, 7, 10, 14])
    min_valid_hours_per_day: int = 18


class DataRangeConfig(BaseModel):
    start_date: str
    end_date: str


class SplitConfig(BaseModel):
    train_end: str
    val_end: str


class BaseProjectConfig(BaseModel):
    station: StationConfig
    forecast: ForecastConfig
    data_range: DataRangeConfig
    splits: SplitConfig
    aqi_pm25_thresholds: dict[str, float]


class FeatureConfig(BaseModel):
    target_col: str = "pm2_5"
    pollutant_cols: list[str]
    weather_cols: list[str]
    imputation: dict[str, Any]
    lags: dict[str, list[int]]
    rolling: dict[str, list[int]]
    cyclical: dict[str, int]
    scaling: dict[str, str]


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_base_config(path: Path | None = None) -> BaseProjectConfig:
    cfg_path = path or (CONFIGS_DIR / "base.yaml")
    return BaseProjectConfig.model_validate(load_yaml(cfg_path))


def load_feature_config(path: Path | None = None) -> FeatureConfig:
    cfg_path = path or (CONFIGS_DIR / "features.yaml")
    return FeatureConfig.model_validate(load_yaml(cfg_path))
