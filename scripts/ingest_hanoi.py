"""Script kéo lịch sử dữ liệu PM2.5 + Khí tượng Hà Nội từ Open-Meteo lưu vào MySQL & Parquet."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from pm25_hanoi.config import DATA_DIR, Settings, load_base_config
from pm25_hanoi.db.repository import TimeSeriesRepository
from pm25_hanoi.ingestion.open_meteo_client import OpenMeteoHanoiClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("ingest_hanoi")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tải dữ liệu PM2.5 và khí tượng Hà Nội từ Open-Meteo vào MySQL & Parquet."
    )
    parser.add_argument("--start-date", type=str, default=None, help="YYYY-MM-DD")
    parser.add_argument("--end-date", type=str, default=None, help="YYYY-MM-DD")
    parser.add_argument(
        "--skip-forecasts",
        action="store_true",
        help="Bỏ qua bước tải bảng weather_forecasts nếu chỉ muốn tải nhanh quan trắc.",
    )
    parser.add_argument(
        "--skip-mysql",
        action="store_true",
        help="Chỉ lưu bản sao Parquet cục bộ (dùng khi chưa bật Docker Desktop).",
    )
    parser.add_argument(
        "--from-parquet-cache",
        action="store_true",
        help="Đọc file Parquet đã tải sẵn và đẩy thẳng vào MySQL mà không cần gọi lại API.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings()
    base_cfg = load_base_config()

    start_date = args.start_date or base_cfg.data_range.start_date
    end_date = args.end_date or base_cfg.data_range.end_date
    station_id = base_cfg.station.id

    raw_dir: Path = DATA_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    obs_parquet = raw_dir / f"{station_id}_observations_{start_date}_{end_date}.parquet"
    fc_parquet = raw_dir / f"{station_id}_weather_forecasts_{start_date}_{end_date}.parquet"

    client = OpenMeteoHanoiClient(
        latitude=base_cfg.station.latitude,
        longitude=base_cfg.station.longitude,
        timezone=base_cfg.station.timezone,
    )

    if args.from_parquet_cache and obs_parquet.exists():
        logger.info("Đang đọc dữ liệu quan trắc từ bản đệm Parquet: %s", obs_parquet)
        obs_df = pd.read_parquet(obs_parquet)
    else:
        logger.info("Bắt đầu thu thập dữ liệu quan trắc Hà Nội (%s -> %s)...", start_date, end_date)
        obs_df = client.fetch_merged_observations(start_date=start_date, end_date=end_date)
        obs_df.to_parquet(obs_parquet)
        logger.info(
            "Đã lưu %d dòng quan trắc (tỷ lệ thiếu PM2.5: %.2f%%) tại %s",
            len(obs_df),
            obs_df["pm2_5"].isna().mean() * 100.0,
            obs_parquet,
        )

    fc_df = None
    if not args.skip_forecasts:
        if args.from_parquet_cache and fc_parquet.exists():
            logger.info("Đang đọc dự báo thời tiết từ bản đệm Parquet: %s", fc_parquet)
            fc_df = pd.read_parquet(fc_parquet)
        else:
            fc_df = client.fetch_historical_weather_forecasts(
                start_date=start_date, end_date=end_date
            )
            fc_df.to_parquet(fc_parquet)
            logger.info("Đã lưu %d dòng dự báo thời tiết lịch sử tại %s", len(fc_df), fc_parquet)

    if not args.skip_mysql:
        repo = TimeSeriesRepository(settings.sqlalchemy_mysql_url)
        repo.init_schema()
        n_obs = repo.upsert_observations(obs_df, station_id=station_id)
        logger.info("Đã Upsert thành công %d bản ghi vào bảng MySQL raw_observations.", n_obs)
        if fc_df is not None:
            n_fc = repo.upsert_weather_forecasts(fc_df, station_id=station_id)
            logger.info(
                "Đã Upsert thành công %d bản ghi vào bảng MySQL weather_forecasts.", n_fc
            )


if __name__ == "__main__":
    main()
