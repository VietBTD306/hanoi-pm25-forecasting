"""Định nghĩa ORM Models (SQLAlchemy 2.0) ánh xạ với 4 bảng Time-Series trong MySQL."""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import BigInteger, Date, DateTime, Float, Index, Integer, String, UniqueConstraint, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Lớp cơ sở cho mọi ORM model trong dự án."""


# SQLite phục vụ unit test cần INTEGER PRIMARY KEY để tự tăng (autoincrement),
# còn MySQL dùng BIGINT cho bảng chuỗi thời gian lớn.
PrimaryKeyInt = BigInteger().with_variant(Integer, "sqlite")


class RawObservation(Base):
    """Bảng lưu dữ liệu quan trắc thực tế theo giờ (Chất lượng không khí + Khí tượng)."""

    __tablename__ = "raw_observations"
    __table_args__ = (
        UniqueConstraint("station_id", "observed_at", name="uq_station_observed_at"),
        Index("idx_observed_at", "observed_at"),
    )

    id: Mapped[int] = mapped_column(PrimaryKeyInt, primary_key=True, autoincrement=True)
    station_id: Mapped[str] = mapped_column(String(64), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    # Chất ô nhiễm (ug/m3)
    pm2_5: Mapped[float | None] = mapped_column(Float, nullable=True)
    pm10: Mapped[float | None] = mapped_column(Float, nullable=True)
    no2: Mapped[float | None] = mapped_column(Float, nullable=True)
    co: Mapped[float | None] = mapped_column(Float, nullable=True)
    o3: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Khí tượng thực đo
    temperature_2m: Mapped[float | None] = mapped_column(Float, nullable=True)
    relative_humidity_2m: Mapped[float | None] = mapped_column(Float, nullable=True)
    surface_pressure: Mapped[float | None] = mapped_column(Float, nullable=True)
    precipitation: Mapped[float | None] = mapped_column(Float, nullable=True)
    wind_speed_10m: Mapped[float | None] = mapped_column(Float, nullable=True)
    wind_direction_10m: Mapped[float | None] = mapped_column(Float, nullable=True)
    boundary_layer_height: Mapped[float | None] = mapped_column(Float, nullable=True)

    source: Mapped[str] = mapped_column(String(64), nullable=False, default="open_meteo")
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now(), onupdate=func.now()
    )


class WeatherForecast(Base):
    """Bảng lưu dự báo khí tượng lịch sử (tránh dùng khí tượng thực đo tương lai gây leakage)."""

    __tablename__ = "weather_forecasts"
    __table_args__ = (
        UniqueConstraint("station_id", "target_at", name="uq_station_target_at"),
        Index("idx_forecast_target_at", "target_at"),
    )

    id: Mapped[int] = mapped_column(PrimaryKeyInt, primary_key=True, autoincrement=True)
    station_id: Mapped[str] = mapped_column(String(64), nullable=False)
    target_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    forecast_temperature_2m: Mapped[float | None] = mapped_column(Float, nullable=True)
    forecast_relative_humidity_2m: Mapped[float | None] = mapped_column(Float, nullable=True)
    forecast_surface_pressure: Mapped[float | None] = mapped_column(Float, nullable=True)
    forecast_precipitation: Mapped[float | None] = mapped_column(Float, nullable=True)
    forecast_wind_speed_10m: Mapped[float | None] = mapped_column(Float, nullable=True)
    forecast_wind_direction_10m: Mapped[float | None] = mapped_column(Float, nullable=True)
    forecast_boundary_layer_height: Mapped[float | None] = mapped_column(Float, nullable=True)

    source: Mapped[str] = mapped_column(
        String(64), nullable=False, default="open_meteo_historical_forecast"
    )
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now()
    )


class ModelPrediction(Base):
    """Bảng lưu dự báo đa bước H=1..24 của từng mô hình và từng chiến lược vận hành."""

    __tablename__ = "model_predictions"
    __table_args__ = (
        UniqueConstraint(
            "station_id", "model_name", "strategy", "issued_at", "horizon_h", name="uq_pred_key"
        ),
        Index("idx_model_strategy_target", "model_name", "strategy", "target_at"),
    )

    id: Mapped[int] = mapped_column(PrimaryKeyInt, primary_key=True, autoincrement=True)
    station_id: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    strategy: Mapped[str] = mapped_column(String(32), nullable=False)
    issued_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    target_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    horizon_h: Mapped[int] = mapped_column(Integer, nullable=False)
    y_pred: Mapped[float] = mapped_column(Float, nullable=False)
    y_true: Mapped[float | None] = mapped_column(Float, nullable=True)
    abs_error: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now()
    )


class DriftEvent(Base):
    """Bảng lưu sự kiện phát hiện Concept Drift theo thời gian thực."""

    __tablename__ = "drift_events"
    __table_args__ = (Index("idx_drift_detected_at", "station_id", "detected_at"),)

    id: Mapped[int] = mapped_column(PrimaryKeyInt, primary_key=True, autoincrement=True)
    station_id: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    detector_name: Mapped[str] = mapped_column(String(32), nullable=False)
    detected_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    metric_value: Mapped[float] = mapped_column(Float, nullable=False)
    notes: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now()
    )


class GroundObservation(Base):
    """Bảng lưu số đo bụi mịn PM2.5 trực tiếp từ cảm biến mặt đất (OpenAQ v3 / WAQI)."""

    __tablename__ = "ground_observations"
    __table_args__ = (
        UniqueConstraint(
            "station_id", "sensor_id", "observed_at", name="uq_ground_station_sensor_ts"
        ),
        Index("idx_ground_observed_at", "station_id", "observed_at"),
    )

    id: Mapped[int] = mapped_column(PrimaryKeyInt, primary_key=True, autoincrement=True)
    station_id: Mapped[str] = mapped_column(String(64), nullable=False)
    sensor_id: Mapped[str] = mapped_column(String(64), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    ground_pm2_5: Mapped[float | None] = mapped_column(Float, nullable=True)
    qc_flag: Mapped[str] = mapped_column(String(32), nullable=False, default="OK")
    source: Mapped[str] = mapped_column(String(64), nullable=False, default="openaq_v3")
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now()
    )


class DailyObservation(Base):
    """Bảng tổng hợp theo ngày (1D) phục vụ nhánh Dự báo Dài hạn (7d / 14d)."""

    __tablename__ = "daily_observations"
    __table_args__ = (
        UniqueConstraint("station_id", "observed_date", name="uq_daily_station_date"),
        Index("idx_daily_date", "observed_date"),
    )

    id: Mapped[int] = mapped_column(PrimaryKeyInt, primary_key=True, autoincrement=True)
    station_id: Mapped[str] = mapped_column(String(64), nullable=False)
    observed_date: Mapped[date] = mapped_column(Date, nullable=False)
    pm2_5_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    pm2_5_max: Mapped[float | None] = mapped_column(Float, nullable=True)
    valid_hours_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    temperature_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    temperature_max: Mapped[float | None] = mapped_column(Float, nullable=True)
    temperature_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    humidity_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    pressure_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    precipitation_sum: Mapped[float | None] = mapped_column(Float, nullable=True)
    wind_speed_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    blh_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    blh_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(64), nullable=False, default="daily_rollup")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now(), onupdate=func.now()
    )


class CrawlerRun(Base):
    """Bảng lưu lịch sử chạy & Watermark của Crawler Automation để tự động Backfill."""

    __tablename__ = "crawler_runs"
    __table_args__ = (Index("idx_crawler_job_status", "job_name", "status", "watermark_at"),)

    id: Mapped[int] = mapped_column(PrimaryKeyInt, primary_key=True, autoincrement=True)
    job_name: Mapped[str] = mapped_column(String(64), nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    watermark_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    rows_written: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    error_message: Mapped[str | None] = mapped_column(String(500), nullable=True)
