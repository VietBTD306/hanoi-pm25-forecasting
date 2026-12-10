"""
Bộ kiểm thử nghiêm ngặt cho Phase 1:
1. Kiểm chứng 0% Data Leakage bằng kỹ thuật Adversarial Future Perturbation (phá hủy toàn bộ tương lai > t).
2. Kiểm chứng chống lỗi lệch lag khi chuỗi thô bị đứt quãng mốc giờ (Hidden Timestamp Gap).
3. Kiểm chứng chặn rò rỉ nhãn biên tập (Boundary Horizon Embargo t + 24h <= train_end).
4. Kiểm chứng Idempotent Upsert & Truy vấn Point-in-Time của TimeSeriesRepository.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pm25_hanoi.config import load_base_config, load_feature_config
from pm25_hanoi.db.repository import TimeSeriesRepository
from pm25_hanoi.features.engineering import TimeSeriesFeatureBuilder
from pm25_hanoi.features.imputer import CausalTimeSeriesImputer
from pm25_hanoi.features.pipeline import LeakFreeFeatureStore
from pm25_hanoi.features.scaler import OnlineRunningScaler
from pm25_hanoi.ingestion.open_meteo_client import align_hourly_grid


def _make_synthetic_hanoi_df(start: str = "2024-01-01", hours: int = 800) -> pd.DataFrame:
    """Sinh chuỗi khí tượng + PM2.5 tổng hợp có chu kỳ ngày và các khoảng khuyết thực tế."""
    rng = np.random.default_rng(42)
    idx = pd.date_range(start=start, periods=hours, freq="1h", name="observed_at")
    t = np.arange(hours, dtype="float64")

    df = pd.DataFrame(
        {
            "pm2_5": 45.0 + 20.0 * np.sin(2 * np.pi * t / 24.0) + rng.normal(0, 5.0, hours),
            "pm10": 75.0 + 25.0 * np.sin(2 * np.pi * t / 24.0) + rng.normal(0, 8.0, hours),
            "no2": 30.0 + rng.normal(0, 4.0, hours),
            "co": 600.0 + rng.normal(0, 50.0, hours),
            "o3": 40.0 + rng.normal(0, 6.0, hours),
            "temperature_2m": 22.0 + 5.0 * np.sin(2 * np.pi * (t - 6) / 24.0),
            "relative_humidity_2m": np.clip(75.0 + rng.normal(0, 8.0, hours), 30.0, 100.0),
            "surface_pressure": 1012.0 + rng.normal(0, 2.0, hours),
            "precipitation": np.maximum(0.0, rng.normal(-1.0, 1.5, hours)),
            "wind_speed_10m": np.abs(10.0 + rng.normal(0, 3.0, hours)),
            "wind_direction_10m": rng.uniform(0.0, 360.0, hours),
            "boundary_layer_height": np.clip(
                450.0 + 250.0 * np.sin(2 * np.pi * (t - 8) / 24.0), 80.0, 1500.0
            ),
        },
        index=idx,
    )
    # Cài các khoảng khuyết ngắn (2h) và dài (6h) để thử lửa CausalTimeSeriesImputer
    df.iloc[50:52, 0] = np.nan
    df.iloc[210:216, 0] = np.nan
    df.iloc[420:425, :] = np.nan
    return df


def test_adversarial_future_perturbation_zero_leakage() -> None:
    """
    BÀI TEST VÀNG CHỐNG DATA LEAKAGE:
    Nếu thay đổi toàn bộ dữ liệu sau mốc cutoff t thành giá trị cực đoan (999,999 hoặc NaN),
    mọi đặc trưng X_s và cửa sổ 3D tại s <= t BẮT BUỘC phải giống hệt từng bit (atol=0)!
    """
    base_cfg = load_base_config()
    feat_cfg = load_feature_config()
    raw_orig = _make_synthetic_hanoi_df(hours=900)

    train_end = raw_orig.index[450]
    probe_cutoff = raw_orig.index[650]

    # Fit Feature Store chỉ trên phần <= train_end
    store = LeakFreeFeatureStore(base_cfg, feat_cfg)
    raw_train = raw_orig.loc[:train_end]
    store.imputer.fit(raw_train)

    imputed_orig = store.imputer.transform(raw_orig)
    x_orig = store.builder.transform_tabular_features(imputed_orig)
    seq_orig = store.builder.build_sequence_base_frame(imputed_orig)

    # Tấn công: Phá hủy toàn bộ dữ liệu tương lai > probe_cutoff
    raw_corrupted = raw_orig.copy()
    future_mask = raw_corrupted.index > probe_cutoff
    raw_corrupted.loc[future_mask, "pm2_5"] = 999_999.0
    raw_corrupted.loc[future_mask, "temperature_2m"] = -273.15
    raw_corrupted.iloc[-30:, :] = np.nan

    imputed_corrupted = store.imputer.transform(raw_corrupted)
    x_corrupted = store.builder.transform_tabular_features(imputed_corrupted)
    seq_corrupted = store.builder.build_sequence_base_frame(imputed_corrupted)

    # Kiểm chứng bit-for-bit tại mọi mốc <= probe_cutoff
    pd.testing.assert_frame_equal(
        imputed_orig.loc[:probe_cutoff],
        imputed_corrupted.loc[:probe_cutoff],
        check_exact=True,
    )
    np.testing.assert_allclose(
        x_orig.loc[raw_orig.index[200]:probe_cutoff].to_numpy(),
        x_corrupted.loc[raw_orig.index[200]:probe_cutoff].to_numpy(),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        seq_orig.loc[:probe_cutoff].to_numpy(),
        seq_corrupted.loc[:probe_cutoff].to_numpy(),
        rtol=0.0,
        atol=0.0,
    )


def test_hidden_timestamp_gap_alignment_preserves_exact_24h_lag() -> None:
    """
    Chứng minh: Khi bảng thô bị rơi mất 5 dòng giờ liên tiếp, align_hourly_grid + FeatureBuilder
    vẫn đảm bảo pm2_5_lag_24 lấy đúng giá trị cách đó 24 GIỜ đồng hồ chứ không phải 24 DÒNG!
    """
    df_full = _make_synthetic_hanoi_df(hours=100)
    # Cố tình xóa hẳn 5 dòng khỏi DataFrame (giả lập API trả thiếu mốc giờ)
    dropped_timestamps = df_full.index[40:45]
    df_gappy = df_full.drop(index=dropped_timestamps)
    assert len(df_gappy) == 95

    aligned = align_hourly_grid(df_gappy)
    assert len(aligned) == 100
    assert aligned.loc[dropped_timestamps, "pm2_5"].isna().all()

    imputer = CausalTimeSeriesImputer(target_cols=list(df_full.columns), ffill_limit_hours=2)
    imputer.fit(df_full.iloc[:35])
    imputed = imputer.transform(df_gappy)

    builder = TimeSeriesFeatureBuilder()
    x_tab = builder.transform_tabular_features(imputed)

    check_time = df_full.index[60]
    expected_24h_ago = imputed.loc[check_time - pd.Timedelta(hours=24), "pm2_5"]
    assert x_tab.loc[check_time, "pm2_5_lag_24"] == pytest.approx(expected_24h_ago)


def test_split_bundle_enforces_horizon_embargo_and_3d_windows() -> None:
    """
    Kiểm chứng Boundary Label Embargo:
    Mẫu cuối cùng của tập Train ở gốc t phải thỏa mãn t + 24h <= train_end,
    đảm bảo nhãn Y của Train không bao giờ thò sang tập Validation!
    """
    base_cfg = load_base_config()
    feat_cfg = load_feature_config()
    raw_df = _make_synthetic_hanoi_df(hours=900)

    train_end = raw_df.index[500]
    val_end = raw_df.index[700]

    store = LeakFreeFeatureStore(base_cfg, feat_cfg)
    bundle = store.build_splits(
        raw_df,
        train_end=train_end,
        val_end=val_end,
        sequence_lookback=72,
    )

    horizon_delta = pd.Timedelta(hours=base_cfg.forecast.horizon)
    assert bundle.train_origins.max() + horizon_delta <= train_end
    assert bundle.val_origins.min() > train_end
    assert bundle.val_origins.max() + horizon_delta <= val_end
    assert bundle.test_origins.min() > val_end

    # Kiểm tra trích xuất cửa sổ 3D cho RNN/LSTM/GRU
    x_3d_val = store.extract_3d_windows(bundle.seq_frame_scaled, bundle.val_origins, lookback=72)
    assert x_3d_val.shape == (len(bundle.val_origins), 72, bundle.seq_frame_scaled.shape[1])

    # Dòng cuối cùng trong cửa sổ 3D của mẫu val đầu tiên phải khớp chính xác vector tại t = val_origins[0]
    first_val_origin = bundle.val_origins[0]
    expected_last_step = bundle.seq_frame_scaled.loc[first_val_origin].to_numpy(dtype=np.float32)
    np.testing.assert_allclose(x_3d_val[0, -1, :], expected_last_step, rtol=1e-6, atol=1e-6)


def test_wind_vector_continuity_across_north_360_boundary() -> None:
    """Hướng gió 359 độ và 1 độ (cùng là gió Bắc) phải có vector (u, v) xấp xỉ nhau."""
    spd = pd.Series([15.0, 15.0])
    wdir = pd.Series([359.0, 1.0])
    u, v = TimeSeriesFeatureBuilder.compute_wind_vectors(spd, wdir)
    assert abs(u.iloc[0] - u.iloc[1]) < 0.6
    assert abs(v.iloc[0] - v.iloc[1]) < 0.01
    # Gió thổi từ Bắc xuống Nam -> thành phần v (Nam -> Bắc) phải mang dấu âm
    assert v.iloc[0] < -14.9


def test_repository_idempotent_upsert_and_point_in_time_query() -> None:
    """Kiểm chứng Upsert không nhân đôi bản ghi và truy vấn Point-in-Time chặn dữ liệu > cutoff."""
    repo = TimeSeriesRepository("sqlite:///:memory:")
    repo.init_schema()

    df = _make_synthetic_hanoi_df(hours=48)
    n1 = repo.upsert_observations(df, station_id="hanoi_center", batch_size=20)
    assert n1 == 48

    # Cập nhật lại giá trị PM2.5 tại giờ thứ 10 và Upsert lần 2
    df_updated = df.copy()
    target_ts = df.index[10]
    df_updated.loc[target_ts, "pm2_5"] = 188.5
    repo.upsert_observations(df_updated.iloc[:15], station_id="hanoi_center")

    full_loaded = repo.load_observations_up_to("hanoi_center")
    assert len(full_loaded) == 48  # Không bị trùng dòng!
    assert full_loaded.loc[target_ts, "pm2_5"] == pytest.approx(188.5)

    # Truy vấn Point-in-Time tại giờ thứ 20: không được lọt bất kỳ dòng nào > index[20]
    cutoff = df.index[20]
    pit_loaded = repo.load_observations_up_to("hanoi_center", cutoff_time=cutoff)
    assert len(pit_loaded) == 21
    assert pit_loaded.index.max() == cutoff


def test_online_running_scaler_matches_sample_mean_std() -> None:
    """Kiểm chứng thuật toán Welford trực tuyến khớp chính xác với mean/std mẫu của NumPy."""
    rng = np.random.default_rng(7)
    data = rng.normal(loc=50.0, scale=12.0, size=(200, 4))

    online_scaler = OnlineRunningScaler()
    online_scaler.partial_fit(data[:120])
    online_scaler.partial_fit(data[120:])

    np.testing.assert_allclose(online_scaler.mean_, data.mean(axis=0), rtol=1e-10)
    np.testing.assert_allclose(online_scaler.std_, data.std(axis=0, ddof=1), rtol=1e-10)
