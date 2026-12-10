"""Client thu thập dữ liệu bụi mịn PM2.5, khí phụ trợ và khí tượng Hà Nội từ Open-Meteo."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any

import httpx
import pandas as pd
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
LIVE_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

AQ_API_TO_COL: dict[str, str] = {
    "pm2_5": "pm2_5",
    "pm10": "pm10",
    "nitrogen_dioxide": "no2",
    "carbon_monoxide": "co",
    "ozone": "o3",
}

WEATHER_API_COLS: list[str] = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "boundary_layer_height",
]


def _iter_date_chunks(start_date: str, end_date: str, chunk_days: int = 180) -> list[tuple[str, str]]:
    """Chia khoảng thời gian nhiều năm thành từng chặng ~6 tháng để tránh quá tải API."""
    cur = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    if cur > end:
        raise ValueError(f"start_date ({start_date}) không được lớn hơn end_date ({end_date})")

    chunks: list[tuple[str, str]] = []
    while cur <= end:
        chunk_end = min(cur + timedelta(days=chunk_days - 1), end)
        chunks.append((cur.isoformat(), chunk_end.isoformat()))
        cur = chunk_end + timedelta(days=1)
    return chunks


def align_hourly_grid(
    df: pd.DataFrame,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """
    Căn chỉnh DataFrame lên lưới thời gian đều đặn từng 1 giờ (freq='1h').

    TẠI SAO BƯỚC NÀY TỐI QUAN TRỌNG?
    Nếu API bị khuyết 2 mốc giờ (ví dụ mất dòng 02:00 và 03:00), hàm .shift(24) của Pandas
    sẽ dịch lùi 24 DÒNG thay vì 24 GIỜ -> vô tình lấy nhầm giá trị cách đó 26 tiếng!
    Hàm này ép mọi mốc giờ bị khuyết hiện nguyên hình thành dòng chứa NaN đúng vị trí.
    """
    if df.empty:
        return df

    work = df.copy()
    if not isinstance(work.index, pd.DatetimeIndex):
        if "observed_at" in work.columns:
            work["observed_at"] = pd.to_datetime(work["observed_at"])
            work = work.set_index("observed_at")
        else:
            work.index = pd.to_datetime(work.index)

    work.index = work.index.tz_localize(None)
    # Loại bỏ dòng trùng timestamp (nếu có) bằng cách giữ bản ghi đầu tiên
    work = work[~work.index.duplicated(keep="first")].sort_index()

    grid_start = (
        pd.Timestamp(f"{start_date} 00:00:00") if start_date else work.index.min().floor("h")
    )
    grid_end = pd.Timestamp(f"{end_date} 23:00:00") if end_date else work.index.max().floor("h")

    full_grid = pd.date_range(start=grid_start, end=grid_end, freq="1h", name=work.index.name)
    return work.reindex(full_grid)


class OpenMeteoHanoiClient:
    """Client đồng bộ tải lịch sử Air Quality, Weather Reanalysis và Historical Weather Forecast."""

    def __init__(
        self,
        latitude: float = 21.0285,
        longitude: float = 105.8542,
        timezone: str = "Asia/Ho_Chi_Minh",
        timeout_sec: float = 45.0,
    ) -> None:
        self.latitude = latitude
        self.longitude = longitude
        self.timezone = timezone
        self.timeout_sec = timeout_sec

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1.5, min=2, max=20),
        reraise=True,
    )
    def _get_hourly_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            payload = resp.json()
            if "hourly" not in payload or "time" not in payload["hourly"]:
                raise ValueError(f"Phản hồi từ {url} thiếu trường 'hourly.time'")
            return payload["hourly"]

    def fetch_air_quality(
        self, start_date: str, end_date: str, chunk_days: int = 180
    ) -> pd.DataFrame:
        """Tải PM2.5 và các khí phụ trợ (PM10, NO2, CO, O3) theo từng chặng."""
        frames: list[pd.DataFrame] = []
        hourly_vars = ",".join(AQ_API_TO_COL.keys())

        for c_start, c_end in _iter_date_chunks(start_date, end_date, chunk_days=chunk_days):
            logger.info("Đang tải Air Quality Hà Nội: %s -> %s", c_start, c_end)
            hourly = self._get_hourly_json(
                AIR_QUALITY_URL,
                params={
                    "latitude": self.latitude,
                    "longitude": self.longitude,
                    "hourly": hourly_vars,
                    "timezone": self.timezone,
                    "start_date": c_start,
                    "end_date": c_end,
                },
            )
            chunk_df = pd.DataFrame(hourly).rename(columns={"time": "observed_at", **AQ_API_TO_COL})
            frames.append(chunk_df)

        merged = pd.concat(frames, ignore_index=True)
        merged["observed_at"] = pd.to_datetime(merged["observed_at"])
        merged = merged.set_index("observed_at")
        return align_hourly_grid(merged, start_date=start_date, end_date=end_date)

    def fetch_weather_observations(
        self, start_date: str, end_date: str, chunk_days: int = 180
    ) -> pd.DataFrame:
        """Tải khí tượng tái phân tích (ERA5) bao gồm cả Độ cao lớp biên (BLH)."""
        frames: list[pd.DataFrame] = []
        hourly_vars = ",".join(WEATHER_API_COLS)

        for c_start, c_end in _iter_date_chunks(start_date, end_date, chunk_days=chunk_days):
            logger.info("Đang tải Weather Archive Hà Nội: %s -> %s", c_start, c_end)
            hourly = self._get_hourly_json(
                WEATHER_ARCHIVE_URL,
                params={
                    "latitude": self.latitude,
                    "longitude": self.longitude,
                    "hourly": hourly_vars,
                    "timezone": self.timezone,
                    "start_date": c_start,
                    "end_date": c_end,
                },
            )
            chunk_df = pd.DataFrame(hourly).rename(columns={"time": "observed_at"})
            frames.append(chunk_df)

        merged = pd.concat(frames, ignore_index=True)
        merged["observed_at"] = pd.to_datetime(merged["observed_at"])
        merged = merged.set_index("observed_at")
        return align_hourly_grid(merged, start_date=start_date, end_date=end_date)

    def fetch_historical_weather_forecasts(
        self, start_date: str, end_date: str, chunk_days: int = 180
    ) -> pd.DataFrame:
        """
        Tải dự báo thời tiết quá khứ (Historical Forecast API) để dùng hợp lệ
        cho khung dự báo tương lai [t+1, t+24] mà không rò rỉ quan trắc thực tế.
        """
        frames: list[pd.DataFrame] = []
        hourly_vars = ",".join(WEATHER_API_COLS)
        rename_map = {col: f"forecast_{col}" for col in WEATHER_API_COLS}

        for c_start, c_end in _iter_date_chunks(start_date, end_date, chunk_days=chunk_days):
            logger.info("Đang tải Historical Weather Forecast Hà Nội: %s -> %s", c_start, c_end)
            hourly = self._get_hourly_json(
                HISTORICAL_FORECAST_URL,
                params={
                    "latitude": self.latitude,
                    "longitude": self.longitude,
                    "hourly": hourly_vars,
                    "timezone": self.timezone,
                    "start_date": c_start,
                    "end_date": c_end,
                },
            )
            chunk_df = pd.DataFrame(hourly).rename(columns={"time": "target_at", **rename_map})
            frames.append(chunk_df)

        merged = pd.concat(frames, ignore_index=True)
        merged["target_at"] = pd.to_datetime(merged["target_at"])
        merged = merged.set_index("target_at")
        aligned = align_hourly_grid(merged, start_date=start_date, end_date=end_date)
        aligned.index.name = "target_at"
        return aligned

    def fetch_merged_observations(
        self, start_date: str, end_date: str, chunk_days: int = 180
    ) -> pd.DataFrame:
        """Tải và ghép đồng bộ Air Quality + Weather Observations lên cùng lưới 1h."""
        aq_df = self.fetch_air_quality(start_date, end_date, chunk_days=chunk_days)
        wx_df = self.fetch_weather_observations(start_date, end_date, chunk_days=chunk_days)
        merged = aq_df.join(wx_df, how="outer")
        merged.index.name = "observed_at"
        return align_hourly_grid(merged, start_date=start_date, end_date=end_date)

    def fetch_live_weather_forecast(self, forecast_days: int = 14) -> pd.DataFrame:
        """
        Tải dự báo thời tiết vận hành thực tế cho 1..16 ngày tới từ Open-Meteo Forecast API.
        Dùng cho Crawler Automation cung cấp Known-Future Covariates cho cả nhánh 72h & 14 ngày.
        """
        hourly_vars = ",".join(WEATHER_API_COLS)
        rename_map = {col: f"forecast_{col}" for col in WEATHER_API_COLS}
        hourly = self._get_hourly_json(
            LIVE_FORECAST_URL,
            params={
                "latitude": self.latitude,
                "longitude": self.longitude,
                "hourly": hourly_vars,
                "timezone": self.timezone,
                "forecast_days": min(max(1, forecast_days), 16),
            },
        )
        df = pd.DataFrame(hourly).rename(columns={"time": "target_at", **rename_map})
        df["target_at"] = pd.to_datetime(df["target_at"])
        df = df.set_index("target_at").sort_index()
        df["source"] = "open_meteo_live_forecast"
        return df
