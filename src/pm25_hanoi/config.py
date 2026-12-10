"""Quản lý cấu hình tập trung từ file .env và thư mục configs/*.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"


class Settings(BaseSettings):
    """Đọc biến môi trường kết nối MySQL, MLflow, OpenAQ v3, WAQI và thông số trạm."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    mysql_root_password: str = "pm25_root_secret"
    mysql_database: str = "pm25_hanoi_db"
    mysql_user: str = "pm25_user"
    mysql_password: str = "pm25_password"
    mysql_host: str = "127.0.0.1"
    mysql_port: int = 3307

    mlflow_tracking_uri: str = "http://127.0.0.1:5000"

    station_id: str = "hanoi_center"
    station_lat: float = 21.0285
    station_lon: float = 105.8542
    station_timezone: str = "Asia/Ho_Chi_Minh"

    # API Keys cho dữ liệu trạm mặt đất
    openaq_api_key: str = ""
    openaq_sensor_id: str = ""
    waqi_api_token: str = ""

    @property
    def sqlalchemy_mysql_url(self) -> str:
        """Tạo chuỗi kết nối SQLAlchemy dùng driver PyMySQL an toàn ký tự đặc biệt."""
        escaped_pw = quote_plus(self.mysql_password)
        return (
            f"mysql+pymysql://{self.mysql_user}:{escaped_pw}"
            f"@{self.mysql_host}:{self.mysql_port}/{self.mysql_database}?charset=utf8mb4"
        )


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


class CrawlerJobConfig(BaseModel):
    enabled: bool = True
    cron: str
    backfill_max_days: int = 7
    forecast_horizon_hours: int = 72
    forecast_horizon_days: int = 14
    min_valid_hours_per_day: int = 18


class CrawlerConfig(BaseModel):
    timezone: str = "Asia/Ho_Chi_Minh"
    jobs: dict[str, CrawlerJobConfig]
    ground_sources: dict[str, Any]
    quality_control: dict[str, float]


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_base_config(path: Path | None = None) -> BaseProjectConfig:
    cfg_path = path or (CONFIGS_DIR / "base.yaml")
    return BaseProjectConfig.model_validate(load_yaml(cfg_path))


def load_feature_config(path: Path | None = None) -> FeatureConfig:
    cfg_path = path or (CONFIGS_DIR / "features.yaml")
    return FeatureConfig.model_validate(load_yaml(cfg_path))


def load_crawler_config(path: Path | None = None) -> CrawlerConfig:
    cfg_path = path or (CONFIGS_DIR / "crawler.yaml")
    return CrawlerConfig.model_validate(load_yaml(cfg_path))
