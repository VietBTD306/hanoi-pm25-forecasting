"""Client thu thập dữ liệu quan trắc bụi mịn mặt đất (Ground-level) qua OpenAQ API v3 & WAQI."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import httpx
import pandas as pd
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

OPENAQ_V3_BASE_URL = "https://api.openaq.org/v3"
WAQI_BASE_URL = "https://api.waqi.info/feed"


@dataclass(frozen=True)
class GroundSensorInfo:
    location_id: int
    location_name: str
    sensor_id: int
    parameter: str
    latitude: float | None = None
    longitude: float | None = None


class OpenAQv3Client:
    """
    Client chính thức tương tác OpenAQ API v3 cho các trạm quan trắc mặt đất tại Hà Nội.
    Hỗ trợ tự động dò tìm trạm trong bán kính cấu hình quanh Hà Nội và kéo chuỗi theo giờ.
    """

    def __init__(
        self,
        api_key: str,
        latitude: float = 21.0285,
        longitude: float = 105.8542,
        radius_meters: int = 25000,
        target_timezone: str = "Asia/Ho_Chi_Minh",
        timeout_sec: float = 30.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.latitude = latitude
        self.longitude = longitude
        self.radius_meters = radius_meters
        self.target_timezone = target_timezone
        self.timeout_sec = timeout_sec

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise ValueError(
                "Thiếu OPENAQ_API_KEY trong file .env! Đăng ký miễn phí tại https://explore.openaq.org/register"
            )
        return {"X-API-Key": self.api_key, "Accept": "application/json"}

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1.5, min=2, max=20),
        reraise=True,
    )
    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{OPENAQ_V3_BASE_URL}/{path.lstrip('/')}"
        with httpx.Client(timeout=self.timeout_sec, headers=self._headers()) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            return resp.json()

    def discover_hanoi_pm25_sensors(self, limit: int = 50) -> list[GroundSensorInfo]:
        """Tìm tất cả cảm biến PM2.5 mặt đất đang hoạt động trong bán kính quanh trung tâm Hà Nội."""
        payload = self._get(
            "locations",
            params={
                "coordinates": f"{self.latitude},{self.longitude}",
                "radius": self.radius_meters,
                "limit": limit,
            },
        )
        sensors: list[GroundSensorInfo] = []
        for loc in payload.get("results", []):
            loc_id = int(loc["id"])
            loc_name = str(loc.get("name") or f"hanoi_loc_{loc_id}")
            coords = loc.get("coordinates") or {}
            for s in loc.get("sensors", []):
                param_name = str((s.get("parameter") or {}).get("name", "")).lower()
                if param_name in ("pm25", "pm2.5", "pm2_5"):
                    sensors.append(
                        GroundSensorInfo(
                            location_id=loc_id,
                            location_name=loc_name,
                            sensor_id=int(s["id"]),
                            parameter="pm2_5",
                            latitude=coords.get("latitude"),
                            longitude=coords.get("longitude"),
                        )
                    )
        logger.info("Tìm thấy %d cảm biến PM2.5 mặt đất quanh Hà Nội trên OpenAQ v3.", len(sensors))
        return sensors

    def fetch_sensor_hourly(
        self,
        sensor_id: int,
        datetime_from: datetime | str,
        datetime_to: datetime | str,
        max_pages: int = 50,
    ) -> pd.DataFrame:
        """
        Tải dữ liệu tổng hợp theo giờ (`/v3/sensors/{sensor_id}/hours`) và quy chuẩn
        sang múi giờ UTC+7 (Asia/Ho_Chi_Minh) dạng naive DATETIME để đồng bộ với MySQL.
        """
        dt_from = pd.Timestamp(datetime_from)
        dt_to = pd.Timestamp(datetime_to)
        if dt_from.tzinfo is None:
            dt_from = dt_from.tz_localize(self.target_timezone).tz_convert("UTC")
        if dt_to.tzinfo is None:
            dt_to = dt_to.tz_localize(self.target_timezone).tz_convert("UTC")

        rows: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            payload = self._get(
                f"sensors/{sensor_id}/hours",
                params={
                    "datetime_from": dt_from.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "datetime_to": dt_to.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "limit": 1000,
                    "page": page,
                },
            )
            results = payload.get("results", [])
            if not results:
                break

            for item in results:
                period = item.get("period") or {}
                dt_obj = period.get("datetimeFrom") or {}
                utc_str = dt_obj.get("utc")
                val = item.get("value")
                if utc_str is None:
                    continue
                rows.append(
                    {
                        "observed_at_utc": utc_str,
                        "ground_pm2_5": float(val) if val is not None else None,
                        "sensor_id": str(sensor_id),
                        "source": "openaq_v3",
                    }
                )

            if len(results) < 1000:
                break

        if not rows:
            return pd.DataFrame(columns=["ground_pm2_5", "sensor_id", "source"])

        df = pd.DataFrame(rows)
        ts = (
            pd.to_datetime(df["observed_at_utc"], utc=True)
            .dt.tz_convert(self.target_timezone)
            .dt.tz_localize(None)
            .dt.floor("h")
        )
        df["observed_at"] = ts
        df = df.drop(columns=["observed_at_utc"]).drop_duplicates(subset=["observed_at"], keep="last")
        return df.set_index("observed_at").sort_index()


class WAQIClient:
    """Nguồn dự phòng thu thập nhanh chỉ số PM2.5 thời gian thực tại Hà Nội từ WAQI."""

    def __init__(
        self,
        api_token: str,
        city_slug: str = "hanoi",
        target_timezone: str = "Asia/Ho_Chi_Minh",
        timeout_sec: float = 20.0,
    ) -> None:
        self.api_token = api_token.strip()
        self.city_slug = city_slug
        self.target_timezone = target_timezone
        self.timeout_sec = timeout_sec

    @property
    def is_configured(self) -> bool:
        return bool(self.api_token)

    def fetch_latest_reading(self) -> pd.DataFrame:
        if not self.api_token:
            raise ValueError("Thiếu WAQI_API_TOKEN trong file .env.")
        url = f"{WAQI_BASE_URL}/{self.city_slug}/"
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.get(url, params={"token": self.api_token})
            resp.raise_for_status()
            payload = resp.json()

        if payload.get("status") != "ok":
            raise RuntimeError(f"WAQI trả về lỗi: {payload}")

        data = payload["data"]
        iaqi = data.get("iaqi", {})
        pm25_val = (iaqi.get("pm25") or {}).get("v")
        time_iso = (data.get("time") or {}).get("iso")
        ts = (
            pd.to_datetime(time_iso, utc=True)
            .tz_convert(self.target_timezone)
            .tz_localize(None)
            .floor("h")
            if time_iso
            else pd.Timestamp(datetime.now(timezone.utc))
            .tz_convert(self.target_timezone)
            .tz_localize(None)
            .floor("h")
        )
        return pd.DataFrame(
            [{"ground_pm2_5": float(pm25_val) if pm25_val is not None else None, "sensor_id": f"waqi_{self.city_slug}", "source": "waqi"}],
            index=pd.DatetimeIndex([ts], name="observed_at"),
        )
