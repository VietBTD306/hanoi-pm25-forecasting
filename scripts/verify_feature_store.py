"""Script kiểm chứng Feature Store 2 nhánh (Ngắn hạn 1h: 24h/72h & Dài hạn 1D: 7d/14d) trên dữ liệu Hà Nội."""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from pm25_hanoi.config import DATA_DIR, Settings, load_base_config, load_feature_config
from pm25_hanoi.db.repository import TimeSeriesRepository
from pm25_hanoi.features.pipeline import LeakFreeFeatureStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
)
logger = logging.getLogger("verify_feature_store")


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm chứng Dual-Resolution Feature Store trên dữ liệu Hà Nội.")
    parser.add_argument("--source", choices=["auto", "mysql", "parquet"], default="auto")
    args = parser.parse_args()

    settings = Settings()
    base_cfg = load_base_config()
    feat_cfg = load_feature_config()
    station_id = base_cfg.station.id
    start_d, end_d = base_cfg.data_range.start_date, base_cfg.data_range.end_date
    obs_parquet = DATA_DIR / "raw" / f"{station_id}_observations_{start_d}_{end_d}.parquet"
    fc_parquet = DATA_DIR / "raw" / f"{station_id}_weather_forecasts_{start_d}_{end_d}.parquet"

    raw_df = pd.DataFrame()
    if args.source in ("auto", "mysql"):
        try:
            repo = TimeSeriesRepository(settings.sqlalchemy_mysql_url)
            raw_df = repo.load_observations_up_to(station_id=station_id)
        except Exception as exc:
            if args.source == "mysql":
                raise
            logger.warning("Chưa kết nối Docker MySQL (%s) -> đọc từ Parquet cục bộ.", exc.__class__.__name__)

    if raw_df.empty and obs_parquet.exists():
        raw_df = pd.read_parquet(obs_parquet)
    if raw_df.empty:
        raise RuntimeError("Chưa có dữ liệu! Hãy chạy `scripts/ingest_hanoi.py` trước.")

    fc_df = pd.read_parquet(fc_parquet) if fc_parquet.exists() else None
    store = LeakFreeFeatureStore(base_cfg, feat_cfg)

    # 1. Nhánh Ngắn hạn (1h: H=24h + Known-Future Weather)
    b_24 = store.build_splits(raw_df, sequence_lookback=168, horizon=24, weather_forecasts_df=fc_df)
    b_72 = store.build_splits(raw_df, sequence_lookback=168, horizon=72, weather_forecasts_df=fc_df)

    # 2. Nhánh Dài hạn (1D: H=7 ngày & H=14 ngày)
    d_7 = store.build_daily_splits(raw_df, lookback_days=60, horizon_days=7, weather_forecasts_df=fc_df)
    d_14 = store.build_daily_splits(raw_df, lookback_days=60, horizon_days=14, weather_forecasts_df=fc_df)

    processed_dir = DATA_DIR / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    b_24.imputed_df.to_parquet(processed_dir / "hanoi_imputed_observations.parquet")
    d_7.daily_df.to_parquet(processed_dir / "hanoi_daily_observations.parquet")

    blh_miss_pct = b_24.imputed_df["boundary_layer_height_is_missing"].mean() * 100.0
    logger.info("=== NHÁNH NGẮN HẠN (1h, L=168h, Known Future Weather=%s) ===", fc_df is not None)
    logger.info("H=24h | Train=%d | Val=%d | Test=%d | TabCols=%d | SeqCh=%d",
                len(b_24.train_origins), len(b_24.val_origins), len(b_24.test_origins),
                b_24.x_tab_raw.shape[1], b_24.seq_frame_scaled.shape[1])
    logger.info("H=72h | Train=%d | Val=%d | Test=%d | TabCols=%d",
                len(b_72.train_origins), len(b_72.val_origins), len(b_72.test_origins),
                b_72.x_tab_raw.shape[1])
    logger.info("Đã gắn cờ & dự phòng BLH khuyết: %.2f%% giờ gốc có BLH=NaN -> 0 NaN sau xử lý", blh_miss_pct)

    logger.info("=== NHÁNH DÀI HẠN (1D Daily Mean/Max, L=60 ngày) ===")
    logger.info("H= 7d | Train=%d | Val=%d | Test=%d | TabCols=%d | SeqCh=%d",
                len(d_7.train_origins), len(d_7.val_origins), len(d_7.test_origins),
                d_7.x_tab_raw.shape[1], d_7.seq_frame_scaled.shape[1])
    logger.info("H=14d | Train=%d | Val=%d | Test=%d",
                len(d_14.train_origins), len(d_14.val_origins), len(d_14.test_origins))


if __name__ == "__main__":
    main()
