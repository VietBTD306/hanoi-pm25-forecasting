"""Crawler Automation đồng bộ chu kỳ Ngắn hạn (1h) và Dài hạn (1D) bằng APScheduler + Watermark."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from pm25_hanoi.config import (
    BaseProjectConfig,
    CrawlerConfig,
    Settings,
    load_base_config,
    load_crawler_config,
)
from pm25_hanoi.db.repository import TimeSeriesRepository
from pm25_hanoi.ingestion.open_meteo_client import OpenMeteoHanoiClient
from pm25_hanoi.ingestion.openaq_client import OpenAQv3Client, WAQIClient
from pm25_hanoi.ingestion.quality_control import SpikeSafeQualityController

logger = logging.getLogger(__name__)


def aggregate_hourly_to_daily(
    hourly_df: pd.DataFrame,
    pm25_col: str = "pm2_5",
    min_valid_hours: int = 18,
) -> pd.DataFrame:
    """
    Tổng hợp chuỗi theo giờ (1h) thành bảng theo ngày (1D) cho nhánh Dự báo Dài hạn (7d/14d).
    Áp dụng chuẩn EPA/QCVN: Một ngày chỉ được tính là hợp lệ nếu có >= `min_valid_hours` (18/24 giờ)
    đo PM2.5 hợp lệ; ngày thiếu dữ liệu sẽ trả về NaN cho pm2_5_mean/pm2_5_max để không tạo nhãn nhiễu.
    """
    if hourly_df.empty:
        return pd.DataFrame()

    work = hourly_df.copy()
    if not isinstance(work.index, pd.DatetimeIndex):
        work.index = pd.to_datetime(work.index)
    work["obs_date"] = work.index.normalize()

    grouped = work.groupby("obs_date")
    valid_hours = grouped[pm25_col].count() if pm25_col in work.columns else pd.Series(0, index=grouped.size().index)

    daily = pd.DataFrame(index=valid_hours.index)
    daily.index.name = "observed_date"
    daily["valid_hours_count"] = valid_hours.astype(int)

    if pm25_col in work.columns:
        pm_mean = grouped[pm25_col].mean()
        pm_max = grouped[pm25_col].max()
        mask_invalid = valid_hours < min_valid_hours
        daily["pm2_5_mean"] = pm_mean.mask(mask_invalid, np.nan)
        daily["pm2_5_max"] = pm_max.mask(mask_invalid, np.nan)

    agg_map = {
        "temperature_2m": [("temperature_mean", "mean"), ("temperature_max", "max"), ("temperature_min", "min")],
        "relative_humidity_2m": [("humidity_mean", "mean")],
        "surface_pressure": [("pressure_mean", "mean")],
        "precipitation": [("precipitation_sum", "sum")],
        "wind_speed_10m": [("wind_speed_mean", "mean")],
        "boundary_layer_height": [("blh_min", "min"), ("blh_mean", "mean")],
    }
    for src_col, specs in agg_map.items():
        if src_col in work.columns:
            for out_col, func_name in specs:
                daily[out_col] = getattr(grouped[src_col], func_name)()

    return daily.sort_index()


class HanoiCrawlerPipeline:
    """Thực thi từng chu kỳ thu thập tự động kèm tự động Backfill theo Watermark trong MySQL."""

    def __init__(
        self,
        settings: Settings | None = None,
        base_cfg: BaseProjectConfig | None = None,
        crawler_cfg: CrawlerConfig | None = None,
        repo: TimeSeriesRepository | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.base_cfg = base_cfg or load_base_config()
        self.crawler_cfg = crawler_cfg or load_crawler_config()
        self.tz = ZoneInfo(self.crawler_cfg.timezone)
        self.repo = repo or TimeSeriesRepository(self.settings.sqlalchemy_mysql_url)

        self.meteo_client = OpenMeteoHanoiClient(
            latitude=self.base_cfg.station.latitude,
            longitude=self.base_cfg.station.longitude,
            timezone=self.base_cfg.station.timezone,
        )
        self.openaq_client = OpenAQv3Client(
            api_key=self.settings.openaq_api_key,
            latitude=self.base_cfg.station.latitude,
            longitude=self.base_cfg.station.longitude,
            radius_meters=int(self.crawler_cfg.ground_sources.get("search_radius_meters", 25000)),
            target_timezone=self.base_cfg.station.timezone,
        )
        self.waqi_client = WAQIClient(
            api_token=self.settings.waqi_api_token,
            target_timezone=self.base_cfg.station.timezone,
        )
        qc_cfg = self.crawler_cfg.quality_control
        self.qc = SpikeSafeQualityController(
            pm25_min=float(qc_cfg.get("pm25_min", 0.0)),
            pm25_max=float(qc_cfg.get("pm25_max", 1000.0)),
            pm25_to_pm10_max_ratio=float(qc_cfg.get("pm25_to_pm10_max_ratio", 1.15)),
            flatline_max_consecutive_hours=int(qc_cfg.get("flatline_max_consecutive_hours", 12)),
        )

    def _now_local_naive(self) -> datetime:
        return datetime.now(self.tz).replace(tzinfo=None)

    def _compute_backfill_window(self, job_name: str, max_backfill_days: int = 7) -> tuple[datetime, datetime]:
        """Tính khoảng thời gian cần kéo bù tính từ Watermark thành công gần nhất đến giờ hiện tại."""
        now_hour = self._now_local_naive().replace(minute=0, second=0, microsecond=0)
        last_wm = self.repo.get_last_watermark(job_name)
        earliest_allowed = now_hour - timedelta(days=max_backfill_days)
        if last_wm is None:
            start_dt = now_hour - timedelta(hours=24)
        else:
            start_dt = max(last_wm - timedelta(hours=1), earliest_allowed)
        return start_dt, now_hour

    def run_hourly_short_term_job(self) -> int:
        """
        Job Ngắn hạn (Cron `5 * * * *`):
        1. Tính cửa sổ backfill từ Watermark.
        2. Kéo dữ liệu trạm mặt đất OpenAQ v3 (hoặc fallback WAQI) + áp dụng Spike-Safe QC.
        3. Kéo Open-Meteo quan trắc & dự báo thời tiết 72h tới.
        4. Ghi Upsert vào MySQL và cập nhật Watermark.
        """
        job_name = "hourly_short_term_crawl"
        started_at = self._now_local_naive()
        job_cfg = self.crawler_cfg.jobs[job_name]
        rows_written = 0
        watermark_at: datetime | None = None

        try:
            self.repo.init_schema()
            start_dt, end_dt = self._compute_backfill_window(
                job_name, max_backfill_days=job_cfg.backfill_max_days
            )
            station_id = self.base_cfg.station.id

            # 1. Thu thập dữ liệu cảm biến mặt đất (Ground-level)
            ground_df = pd.DataFrame()
            if self.openaq_client.is_configured:
                sensor_id = int(self.settings.openaq_sensor_id) if self.settings.openaq_sensor_id else None
                if sensor_id is None:
                    discovered = self.openaq_client.discover_hanoi_pm25_sensors()
                    if discovered:
                        sensor_id = discovered[0].sensor_id
                if sensor_id is not None:
                    ground_df = self.openaq_client.fetch_sensor_hourly(
                        sensor_id=sensor_id, datetime_from=start_dt, datetime_to=end_dt
                    )
            elif self.waqi_client.is_configured:
                ground_df = self.waqi_client.fetch_latest_reading()
            else:
                logger.warning(
                    "Chưa cấu hình OPENAQ_API_KEY / WAQI_API_TOKEN trong .env -> bỏ qua nhánh ground sensor."
                )

            if not ground_df.empty:
                cleaned_ground, qc_rep = self.qc.apply(ground_df, pm25_col="ground_pm2_5")
                rows_written += self.repo.upsert_ground_observations(
                    cleaned_ground, station_id=station_id
                )
                logger.info(
                    "Ground QC: %d dòng (OOB=%d, Flatline=%d).",
                    qc_rep.total_rows,
                    qc_rep.out_of_bounds_count,
                    qc_rep.flatline_count,
                )

            # 2. Thu thập Open-Meteo Air Quality & Weather + Live Weather Forecast (72h+)
            obs_df = self.meteo_client.fetch_merged_observations(
                start_date=start_dt.date().isoformat(),
                end_date=end_dt.date().isoformat(),
            )
            obs_df = obs_df.loc[obs_df.index <= pd.Timestamp(end_dt)]
            if not obs_df.empty:
                cleaned_obs, _ = self.qc.apply(obs_df, pm25_col="pm2_5", pm10_col="pm10")
                rows_written += self.repo.upsert_observations(cleaned_obs, station_id=station_id)
                watermark_at = cleaned_obs.index.max().to_pydatetime()

            fc_days = max(3, int(np.ceil(job_cfg.forecast_horizon_hours / 24.0)) + 1)
            fc_df = self.meteo_client.fetch_live_weather_forecast(forecast_days=fc_days)
            rows_written += self.repo.upsert_weather_forecasts(fc_df, station_id=station_id)

            self.repo.record_crawler_run(
                job_name=job_name,
                started_at=started_at,
                finished_at=self._now_local_naive(),
                watermark_at=watermark_at or end_dt,
                rows_written=rows_written,
                status="SUCCESS",
            )
            logger.info("[%s] Hoàn tất: ghi %d dòng, watermark=%s", job_name, rows_written, watermark_at)
            return rows_written
        except Exception as exc:
            logger.exception("[%s] Thất bại: %s", job_name, exc)
            self.repo.record_crawler_run(
                job_name=job_name,
                started_at=started_at,
                finished_at=self._now_local_naive(),
                watermark_at=watermark_at,
                rows_written=rows_written,
                status="FAILED",
                error_message=str(exc),
            )
            raise

    def run_daily_long_term_job(self) -> int:
        """
        Job Dài hạn (Cron `15 0 * * *`):
        1. Tổng hợp Daily Mean & Daily Max PM2.5 cho 7 ngày gần nhất từ raw_observations (chuẩn >= 18/24h).
        2. Kéo dự báo thời tiết NWP 14 ngày tới từ Open-Meteo Forecast API.
        3. Ghi vào bảng daily_observations & weather_forecasts và lưu watermark.
        """
        job_name = "daily_long_term_rollup"
        started_at = self._now_local_naive()
        job_cfg = self.crawler_cfg.jobs[job_name]
        rows_written = 0
        watermark_at: datetime | None = None

        try:
            self.repo.init_schema()
            station_id = self.base_cfg.station.id
            now_dt = self._now_local_naive()
            yesterday_end = now_dt.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(hours=1)
            start_rollup = yesterday_end - timedelta(days=7)

            hourly_df = self.repo.load_observations_up_to(
                station_id=station_id, start_time=start_rollup, cutoff_time=yesterday_end
            )
            if not hourly_df.empty:
                daily_df = aggregate_hourly_to_daily(
                    hourly_df,
                    pm25_col="pm2_5",
                    min_valid_hours=job_cfg.min_valid_hours_per_day,
                )
                rows_written += self.repo.upsert_daily_observations(daily_df, station_id=station_id)
                watermark_at = pd.Timestamp(daily_df.index.max()).to_pydatetime()

            fc_14d = self.meteo_client.fetch_live_weather_forecast(
                forecast_days=job_cfg.forecast_horizon_days
            )
            rows_written += self.repo.upsert_weather_forecasts(fc_14d, station_id=station_id)

            self.repo.record_crawler_run(
                job_name=job_name,
                started_at=started_at,
                finished_at=self._now_local_naive(),
                watermark_at=watermark_at or yesterday_end,
                rows_written=rows_written,
                status="SUCCESS",
            )
            logger.info("[%s] Hoàn tất: ghi %d dòng dài hạn.", job_name, rows_written)
            return rows_written
        except Exception as exc:
            logger.exception("[%s] Thất bại: %s", job_name, exc)
            self.repo.record_crawler_run(
                job_name=job_name,
                started_at=started_at,
                finished_at=self._now_local_naive(),
                watermark_at=watermark_at,
                rows_written=rows_written,
                status="FAILED",
                error_message=str(exc),
            )
            raise


class HanoiCrawlerScheduler:
    """Bộ lập lịch Cron sử dụng APScheduler đồng bộ với mốc dự báo ngắn hạn & dài hạn."""

    def __init__(self, pipeline: HanoiCrawlerPipeline | None = None) -> None:
        self.pipeline = pipeline or HanoiCrawlerPipeline()
        self.cfg = self.pipeline.crawler_cfg
        self.scheduler = BlockingScheduler(timezone=self.cfg.timezone)

    def register_jobs(self) -> None:
        hourly_cfg = self.cfg.jobs["hourly_short_term_crawl"]
        if hourly_cfg.enabled:
            self.scheduler.add_job(
                self.pipeline.run_hourly_short_term_job,
                trigger=CronTrigger.from_crontab(hourly_cfg.cron, timezone=self.cfg.timezone),
                id="hourly_short_term_crawl",
                replace_existing=True,
                max_instances=1,
                coalesce=True,
            )

        daily_cfg = self.cfg.jobs["daily_long_term_rollup"]
        if daily_cfg.enabled:
            self.scheduler.add_job(
                self.pipeline.run_daily_long_term_job,
                trigger=CronTrigger.from_crontab(daily_cfg.cron, timezone=self.cfg.timezone),
                id="daily_long_term_rollup",
                replace_existing=True,
                max_instances=1,
                coalesce=True,
            )

    def start(self) -> None:
        self.register_jobs()
        logger.info(
            "Khởi chạy HanoiCrawlerScheduler (%s) với %d cron jobs...",
            self.cfg.timezone,
            len(self.scheduler.get_jobs()),
        )
        self.scheduler.start()
