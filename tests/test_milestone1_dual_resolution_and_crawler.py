"""Bộ kiểm thử Milestone 1: Spike-Safe QC, Watermark Crawler, BLH Missing Flag & Dual-Resolution 1h/1D."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from pm25_hanoi.config import load_base_config, load_feature_config
from pm25_hanoi.db.repository import TimeSeriesRepository
from pm25_hanoi.features.imputer import CausalTimeSeriesImputer
from pm25_hanoi.features.pipeline import LeakFreeFeatureStore
from pm25_hanoi.ingestion.quality_control import SpikeSafeQualityController
from pm25_hanoi.ingestion.scheduler import aggregate_hourly_to_daily


def _make_long_synthetic_df(days: int = 220) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    hours = days * 24
    idx = pd.date_range("2024-01-01 00:00:00", periods=hours, freq="1h", name="observed_at")
    t = np.arange(hours, dtype="float64")
    return pd.DataFrame(
        {
            "pm2_5": np.clip(50.0 + 25.0 * np.sin(2 * np.pi * t / 24.0) + rng.normal(0, 6.0, hours), 5.0, 280.0),
            "pm10": np.clip(80.0 + 30.0 * np.sin(2 * np.pi * t / 24.0) + rng.normal(0, 8.0, hours), 10.0, 350.0),
            "no2": np.abs(25.0 + rng.normal(0, 4.0, hours)),
            "co": np.abs(650.0 + rng.normal(0, 60.0, hours)),
            "o3": np.abs(45.0 + rng.normal(0, 7.0, hours)),
            "temperature_2m": 22.0 + 6.0 * np.sin(2 * np.pi * (t - 6) / 24.0),
            "relative_humidity_2m": np.clip(78.0 + rng.normal(0, 7.0, hours), 30.0, 100.0),
            "surface_pressure": 1012.0 + rng.normal(0, 2.0, hours),
            "precipitation": np.maximum(0.0, rng.normal(-1.2, 1.5, hours)),
            "wind_speed_10m": np.abs(9.0 + rng.normal(0, 2.5, hours)),
            "wind_direction_10m": rng.uniform(0.0, 360.0, hours),
            "boundary_layer_height": np.clip(420.0 + 200.0 * np.sin(2 * np.pi * (t - 8) / 24.0), 60.0, 1400.0),
        },
        index=idx,
    )


def test_spike_safe_qc_preserves_extreme_hanoi_spikes_but_catches_faults() -> None:
    """
    QC phải:
    - GIỮ NGUYÊN đỉnh ô nhiễm nghịch nhiệt thật (245.0 và 320.0 ug/m3).
    - LOẠI BỎ lỗi cảm biến vật lý (< 0, > 1000) và cảm biến treo cứng (> 12h liên tiếp cùng giá trị).
    """
    idx = pd.date_range("2025-01-01", periods=30, freq="1h")
    vals = [40.0] * 30
    vals[2] = 245.0   # Đỉnh ô nhiễm thật -> phải giữ nguyên!
    vals[3] = 320.0   # Đỉnh cực đoan thật -> phải giữ nguyên!
    vals[5] = -5.0    # Lỗi cảm biến âm -> NaN + OUT_OF_BOUNDS
    vals[6] = 1500.0  # Lỗi cảm biến quá biên -> NaN + OUT_OF_BOUNDS
    for k in range(10, 25):  # 15 giờ liên tiếp đứng yên ở 55.5 -> FLATLINE_FREEZE
        vals[k] = 55.5

    df = pd.DataFrame({"pm2_5": vals, "pm10": [v * 1.3 if v > 0 else 50.0 for v in vals]}, index=idx)
    qc = SpikeSafeQualityController(flatline_max_consecutive_hours=12)
    cleaned, report = qc.apply(df)

    assert cleaned.iloc[2]["pm2_5"] == pytest.approx(245.0)
    assert cleaned.iloc[3]["pm2_5"] == pytest.approx(320.0)
    assert cleaned.iloc[2]["qc_flag"] == "OK"

    assert pd.isna(cleaned.iloc[5]["pm2_5"])
    assert cleaned.iloc[5]["qc_flag"] == "OUT_OF_BOUNDS"
    assert pd.isna(cleaned.iloc[6]["pm2_5"])
    assert report.out_of_bounds_count == 2

    assert cleaned.iloc[10:25]["pm2_5"].isna().all()
    assert (cleaned.iloc[10:25]["qc_flag"] == "FLATLINE_FREEZE").all()
    assert report.flatline_count == 15


def test_blh_missing_flag_and_nwp_fallback() -> None:
    """Kiểm chứng cờ `boundary_layer_height_is_missing` và cơ chế lấy dự phòng từ weather_forecasts."""
    df = _make_long_synthetic_df(days=20)
    df.iloc[300:340, df.columns.get_loc("boundary_layer_height")] = np.nan

    fc_df = pd.DataFrame(
        {"forecast_boundary_layer_height": np.full(len(df), 310.0)},
        index=df.index,
    )
    imputer = CausalTimeSeriesImputer(target_cols=list(df.columns))
    imputer.fit(df.iloc[:240])
    out = imputer.transform(df, weather_forecasts_df=fc_df)

    assert "boundary_layer_height_is_missing" in out.columns
    assert (out.iloc[300:340]["boundary_layer_height_is_missing"] == 1.0).all()
    assert (out.iloc[200:250]["boundary_layer_height_is_missing"] == 0.0).all()
    assert np.allclose(out.iloc[300:340]["boundary_layer_height"].to_numpy(), 310.0)


def test_daily_rollup_enforces_epa_18h_valid_threshold() -> None:
    """Ngày chỉ có 10/24 giờ hợp lệ (< 18h) phải bị gán NaN cho pm2_5_mean/max."""
    df = _make_long_synthetic_df(days=4)
    # Phá 14 giờ của ngày thứ 2 -> chỉ còn 10 giờ hợp lệ
    df.iloc[24 : 24 + 14, df.columns.get_loc("pm2_5")] = np.nan

    daily = aggregate_hourly_to_daily(df, pm25_col="pm2_5", min_valid_hours=18)
    assert len(daily) == 4
    assert daily.iloc[0]["valid_hours_count"] == 24
    assert pd.notna(daily.iloc[0]["pm2_5_mean"])
    assert daily.iloc[1]["valid_hours_count"] == 10
    assert pd.isna(daily.iloc[1]["pm2_5_mean"])
    assert pd.isna(daily.iloc[1]["pm2_5_max"])


def test_dual_resolution_daily_splits_enforce_embargo_and_zero_leakage() -> None:
    """Kiểm chứng nhánh Dài hạn (1D: H=7 ngày, L=60 ngày) tôn trọng Embargo d + 7d <= split_end."""
    base_cfg = load_base_config()
    feat_cfg = load_feature_config()
    raw_df = _make_long_synthetic_df(days=220)

    train_end = "2024-05-15 23:00:00"
    val_end = "2024-06-30 23:00:00"

    store = LeakFreeFeatureStore(base_cfg, feat_cfg)
    d_bundle = store.build_daily_splits(
        raw_df,
        train_end=train_end,
        val_end=val_end,
        lookback_days=60,
        horizon_days=7,
    )

    h_delta = pd.Timedelta(days=7)
    assert d_bundle.train_origins.max() + h_delta <= pd.Timestamp(train_end).normalize()
    assert d_bundle.val_origins.min() > pd.Timestamp(train_end).normalize()
    assert d_bundle.val_origins.max() + h_delta <= pd.Timestamp(val_end).normalize()
    assert d_bundle.test_origins.min() > pd.Timestamp(val_end).normalize()

    x_3d_daily = store.extract_3d_windows(
        d_bundle.seq_frame_scaled, d_bundle.test_origins, lookback=60
    )
    assert x_3d_daily.shape == (len(d_bundle.test_origins), 60, d_bundle.seq_frame_scaled.shape[1])


def test_crawler_watermark_and_ground_upsert_repository() -> None:
    """Kiểm chứng bảng crawler_runs (Watermark) và ground_observations Upsert trên SQLite in-memory."""
    repo = TimeSeriesRepository("sqlite:///:memory:")
    repo.init_schema()

    assert repo.get_last_watermark("hourly_short_term_crawl") is None

    wm1 = datetime(2026, 12, 10, 10, 0, 0)
    repo.record_crawler_run(
        job_name="hourly_short_term_crawl",
        started_at=datetime(2026, 12, 10, 10, 5, 0),
        finished_at=datetime(2026, 12, 10, 10, 5, 12),
        watermark_at=wm1,
        rows_written=48,
        status="SUCCESS",
    )
    assert repo.get_last_watermark("hourly_short_term_crawl") == wm1

    # Upsert ground_observations 2 lần cùng timestamp -> không trùng dòng
    g_df = pd.DataFrame(
        {"ground_pm2_5": [64.2, 71.5], "sensor_id": ["s1", "s1"], "qc_flag": ["OK", "OK"]},
        index=pd.DatetimeIndex([datetime(2026, 12, 10, 9, 0), datetime(2026, 12, 10, 10, 0)], name="observed_at"),
    )
    repo.upsert_ground_observations(g_df, station_id="hanoi_center")
    g_df.iloc[1, 0] = 75.0
    repo.upsert_ground_observations(g_df, station_id="hanoi_center")

    loaded = repo.load_ground_observations_up_to("hanoi_center", cutoff_time=datetime(2026, 12, 10, 10, 0))
    assert len(loaded) == 2
    assert loaded.iloc[1]["ground_pm2_5"] == pytest.approx(75.0)
