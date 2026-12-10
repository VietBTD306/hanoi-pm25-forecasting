"""Repository cung cấp thao tác Bulk Upsert và Truy vấn Point-in-Time trên MySQL."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

import pandas as pd
from sqlalchemy import Engine, create_engine, select
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import sessionmaker

from pm25_hanoi.db.models import Base, RawObservation, WeatherForecast

OBSERVATION_VALUE_COLS: list[str] = [
    "pm2_5",
    "pm10",
    "no2",
    "co",
    "o3",
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "boundary_layer_height",
    "source",
]

FORECAST_VALUE_COLS: list[str] = [
    "forecast_temperature_2m",
    "forecast_relative_humidity_2m",
    "forecast_surface_pressure",
    "forecast_precipitation",
    "forecast_wind_speed_10m",
    "forecast_wind_direction_10m",
    "forecast_boundary_layer_height",
    "source",
]


def _clean_nan(value: Any) -> Any:
    """Chuyển float NaN của Pandas/NumPy sang None để MySQL ghi nhận đúng giá trị NULL."""
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if pd.isna(value):
        return None
    return value


class TimeSeriesRepository:
    """Tầng lưu trữ MySQL (hỗ trợ cả SQLite khi chạy Unit Test độc lập)."""

    def __init__(self, db_url: str, echo: bool = False) -> None:
        connect_args: dict[str, Any] = {}
        engine_kwargs: dict[str, Any] = {"echo": echo, "pool_pre_ping": True}
        if db_url.startswith("mysql"):
            # Tái sử dụng kết nối ổn định với MySQL container
            engine_kwargs["pool_recycle"] = 1800

        self.engine: Engine = create_engine(db_url, connect_args=connect_args, **engine_kwargs)
        self.session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)
        self.dialect_name = self.engine.dialect.name

    def init_schema(self) -> None:
        """Tạo bảng và Index tự động nếu chưa tồn tại."""
        Base.metadata.create_all(self.engine)

    def upsert_observations(
        self,
        df: pd.DataFrame,
        station_id: str,
        batch_size: int = 1000,
    ) -> int:
        """
        Ghi hàng loạt dữ liệu quan trắc theo cơ chế Idempotent Upsert:
        - Trên MySQL: INSERT ... ON DUPLICATE KEY UPDATE
        - Trên SQLite (Test): INSERT ... ON CONFLICT DO UPDATE
        """
        if df.empty:
            return 0

        work = df.copy()
        if "observed_at" not in work.columns:
            work = work.reset_index().rename(columns={"index": "observed_at"})

        work["observed_at"] = pd.to_datetime(work["observed_at"]).dt.tz_localize(None)
        work["station_id"] = station_id
        if "source" not in work.columns:
            work["source"] = "open_meteo"

        present_cols = ["station_id", "observed_at"] + [
            c for c in OBSERVATION_VALUE_COLS if c in work.columns
        ]
        records: list[dict[str, Any]] = [
            {col: _clean_nan(row[col]) for col in present_cols}
            for row in work[present_cols].to_dict(orient="records")
        ]

        total_written = 0
        update_cols = [c for c in present_cols if c not in ("station_id", "observed_at")]

        with self.engine.begin() as conn:
            for start in range(0, len(records), batch_size):
                chunk = records[start : start + batch_size]
                if self.dialect_name == "mysql":
                    stmt = mysql_insert(RawObservation).values(chunk)
                    stmt = stmt.on_duplicate_key_update(
                        {col: stmt.inserted[col] for col in update_cols}
                    )
                elif self.dialect_name == "sqlite":
                    stmt = sqlite_insert(RawObservation).values(chunk)
                    stmt = stmt.on_conflict_do_update(
                        index_elements=["station_id", "observed_at"],
                        set_={col: stmt.excluded[col] for col in update_cols},
                    )
                else:
                    raise NotImplementedError(f"Unsupported SQL dialect: {self.dialect_name}")

                conn.execute(stmt)
                total_written += len(chunk)

        return total_written

    def upsert_weather_forecasts(
        self,
        df: pd.DataFrame,
        station_id: str,
        batch_size: int = 1000,
    ) -> int:
        """Upsert dữ liệu dự báo thời tiết lịch sử vào bảng weather_forecasts."""
        if df.empty:
            return 0

        work = df.copy()
        if "target_at" not in work.columns:
            work = work.reset_index().rename(columns={"index": "target_at"})

        work["target_at"] = pd.to_datetime(work["target_at"]).dt.tz_localize(None)
        work["station_id"] = station_id
        if "source" not in work.columns:
            work["source"] = "open_meteo_historical_forecast"

        present_cols = ["station_id", "target_at"] + [
            c for c in FORECAST_VALUE_COLS if c in work.columns
        ]
        records: list[dict[str, Any]] = [
            {col: _clean_nan(row[col]) for col in present_cols}
            for row in work[present_cols].to_dict(orient="records")
        ]

        total_written = 0
        update_cols = [c for c in present_cols if c not in ("station_id", "target_at")]

        with self.engine.begin() as conn:
            for start in range(0, len(records), batch_size):
                chunk = records[start : start + batch_size]
                if self.dialect_name == "mysql":
                    stmt = mysql_insert(WeatherForecast).values(chunk)
                    stmt = stmt.on_duplicate_key_update(
                        {col: stmt.inserted[col] for col in update_cols}
                    )
                elif self.dialect_name == "sqlite":
                    stmt = sqlite_insert(WeatherForecast).values(chunk)
                    stmt = stmt.on_conflict_do_update(
                        index_elements=["station_id", "target_at"],
                        set_={col: stmt.excluded[col] for col in update_cols},
                    )
                else:
                    raise NotImplementedError(f"Unsupported SQL dialect: {self.dialect_name}")

                conn.execute(stmt)
                total_written += len(chunk)

        return total_written

    def load_observations_up_to(
        self,
        station_id: str,
        cutoff_time: datetime | str | pd.Timestamp | None = None,
        start_time: datetime | str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """
        Truy vấn Point-in-Time: Chỉ lấy các bản ghi có observed_at <= cutoff_time.
        Đây là hàng rào chống Data Leakage ngay từ tầng SQL Index.
        """
        stmt = select(RawObservation).where(RawObservation.station_id == station_id)

        if start_time is not None:
            start_dt = pd.Timestamp(start_time).tz_localize(None).to_pydatetime()
            stmt = stmt.where(RawObservation.observed_at >= start_dt)

        if cutoff_time is not None:
            cutoff_dt = pd.Timestamp(cutoff_time).tz_localize(None).to_pydatetime()
            stmt = stmt.where(RawObservation.observed_at <= cutoff_dt)

        stmt = stmt.order_by(RawObservation.observed_at.asc())

        df = pd.read_sql(stmt, con=self.engine)
        if df.empty:
            return df

        df["observed_at"] = pd.to_datetime(df["observed_at"])
        df = df.drop(columns=["id", "ingested_at", "updated_at"], errors="ignore")
        return df.set_index("observed_at").sort_index()

    def load_weather_forecasts_window(
        self,
        station_id: str,
        start_time: datetime | str | pd.Timestamp,
        end_time: datetime | str | pd.Timestamp,
    ) -> pd.DataFrame:
        """Lấy dự báo thời tiết cho khung giờ [start_time, end_time] (ví dụ [t+1, t+24])."""
        start_dt = pd.Timestamp(start_time).tz_localize(None).to_pydatetime()
        end_dt = pd.Timestamp(end_time).tz_localize(None).to_pydatetime()

        stmt = (
            select(WeatherForecast)
            .where(WeatherForecast.station_id == station_id)
            .where(WeatherForecast.target_at >= start_dt)
            .where(WeatherForecast.target_at <= end_dt)
            .order_by(WeatherForecast.target_at.asc())
        )
        df = pd.read_sql(stmt, con=self.engine)
        if df.empty:
            return df

        df["target_at"] = pd.to_datetime(df["target_at"])
        df = df.drop(columns=["id", "ingested_at"], errors="ignore")
        return df.set_index("target_at").sort_index()
