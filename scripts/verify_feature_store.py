"""Script kiểm tra nhanh dữ liệu trong MySQL / Parquet và in thống kê các tập Train/Val/Test."""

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
    parser = argparse.ArgumentParser(description="Kiểm chứng Feature Store trên dữ liệu Hà Nội.")
    parser.add_argument(
        "--source",
        choices=["auto", "mysql", "parquet"],
        default="auto",
        help="Nguồn đọc dữ liệu thô: ưu tiên MySQL hoặc đọc từ file Parquet cục bộ.",
    )
    args = parser.parse_args()

    settings = Settings()
    base_cfg = load_base_config()
    feat_cfg = load_feature_config()
    station_id = base_cfg.station.id
    obs_parquet = (
        DATA_DIR
        / "raw"
        / f"{station_id}_observations_{base_cfg.data_range.start_date}_{base_cfg.data_range.end_date}.parquet"
    )

    raw_df = pd.DataFrame()
    if args.source in ("auto", "mysql"):
        try:
            repo = TimeSeriesRepository(settings.sqlalchemy_mysql_url)
            raw_df = repo.load_observations_up_to(station_id=station_id)
            if not raw_df.empty:
                logger.info(
                    "Đã đọc %d dòng từ MySQL (%s:%s).",
                    len(raw_df),
                    settings.mysql_host,
                    settings.mysql_port,
                )
        except Exception as exc:
            if args.source == "mysql":
                raise
            logger.warning(
                "Chưa kết nối được Docker MySQL (%s). Chuyển sang đọc bản sao Parquet cục bộ.",
                exc.__class__.__name__,
            )

    if raw_df.empty and obs_parquet.exists():
        raw_df = pd.read_parquet(obs_parquet)
        logger.info("Đã đọc %d dòng từ Parquet: %s", len(raw_df), obs_parquet)

    if raw_df.empty:
        raise RuntimeError(
            "Chưa có dữ liệu! Hãy chạy `scripts/ingest_hanoi.py` trước."
        )

    store = LeakFreeFeatureStore(base_cfg, feat_cfg)
    bundle = store.build_splits(raw_df, sequence_lookback=168)

    processed_dir = DATA_DIR / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    bundle.imputed_df.to_parquet(processed_dir / "hanoi_imputed_observations.parquet")

    logger.info("=== TỔNG KẾT FEATURE STORE HÀ NỘI (H=%dh) ===", base_cfg.forecast.horizon)
    logger.info(
        "Tổng chuỗi quan trắc: %d giờ (%s -> %s)",
        len(bundle.imputed_df),
        bundle.imputed_df.index.min(),
        bundle.imputed_df.index.max(),
    )
    logger.info(
        "Train_Init  : %6d mẫu | %s -> %s",
        len(bundle.train_origins),
        bundle.train_origins.min(),
        bundle.train_origins.max(),
    )
    logger.info(
        "Val_Tuning  : %6d mẫu | %s -> %s",
        len(bundle.val_origins),
        bundle.val_origins.min(),
        bundle.val_origins.max(),
    )
    logger.info(
        "Stream_Test : %6d mẫu | %s -> %s",
        len(bundle.test_origins),
        bundle.test_origins.min(),
        bundle.test_origins.max(),
    )
    logger.info("Số lượng đặc trưng Tabular 2D : %d cột", bundle.x_tab_raw.shape[1])
    logger.info("Số lượng kênh Sequence 3D     : %d kênh", bundle.seq_frame_scaled.shape[1])
    logger.info(
        "Thống kê PM2.5 tập Train      : mean=%.2f ug/m3, std=%.2f ug/m3",
        bundle.target_scaler_mean,
        bundle.target_scaler_std,
    )


if __name__ == "__main__":
    main()
