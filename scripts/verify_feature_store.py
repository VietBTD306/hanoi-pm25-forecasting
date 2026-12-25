"""Script kiểm chứng Feature Store chống Data Leakage trên Frozen Track A (168h -> 24h)."""

from __future__ import annotations

import logging

from pm25_hanoi.config import load_base_config, load_feature_config
from pm25_hanoi.data import load_frozen_track_a
from pm25_hanoi.features.pipeline import LeakFreeFeatureStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
logger = logging.getLogger("verify_feature_store")


def main() -> None:
    base_cfg = load_base_config()
    feat_cfg = load_feature_config()
    raw_df, fc_df = load_frozen_track_a(verify_checksum=True)

    store = LeakFreeFeatureStore(base_cfg, feat_cfg)
    bundle = store.build_splits(
        raw_df,
        sequence_lookback=base_cfg.forecast.lookback_hours,
        horizon=base_cfg.forecast.horizon,
        weather_forecasts_df=fc_df,
    )
    logger.info(
        "Track A (168h -> 24h) | Train=%d | Val=%d | Test=%d | Tabular=%d cột | Sequence=%d kênh",
        len(bundle.train_origins),
        len(bundle.val_origins),
        len(bundle.test_origins),
        bundle.x_tab_raw.shape[1],
        bundle.seq_frame_scaled.shape[1],
    )


if __name__ == "__main__":
    main()
