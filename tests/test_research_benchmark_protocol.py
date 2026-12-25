"""Kiểm thử khung nghiên cứu Benchmark: Frozen Track A, Expanding CV, 4-Axis Metrics & Diebold-Mariano."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pm25_hanoi.config import load_base_config, load_feature_config
from pm25_hanoi.data import load_frozen_track_a, verify_frozen_manifest
from pm25_hanoi.evaluation import (
    SeasonalExpandingCVSplitter,
    compute_seasonal_naive_scale,
    diebold_mariano_test,
    evaluate_forecast,
    holm_bonferroni_correction,
)
from pm25_hanoi.features.pipeline import LeakFreeFeatureStore
from pm25_hanoi.models import SeasonalNaiveForecaster


def test_frozen_track_a_manifest_and_integrity() -> None:
    manifest = verify_frozen_manifest()
    assert manifest["dataset_id"] == "hanoi_pm25_track_a_v1"
    obs, fc = load_frozen_track_a(verify_checksum=True)
    assert len(obs) == 33600
    assert len(fc) == 33600
    assert obs["pm2_5"].isna().sum() == 0


def test_targets_never_use_imputed_pm25() -> None:
    """Đảm bảo origin có nhãn tương lai bị khuyết trong dữ liệu gốc bị loại khỏi usable_origins."""
    base_cfg = load_base_config()
    feat_cfg = load_feature_config()
    rng = np.random.default_rng(1)
    idx = pd.date_range("2024-01-01", periods=600, freq="1h", name="observed_at")
    df = pd.DataFrame(
        {
            "pm2_5": 40.0 + rng.normal(0, 5.0, 600),
            "pm10": 70.0 + rng.normal(0, 5.0, 600),
            "no2": 20.0 + rng.normal(0, 2.0, 600),
            "co": 500.0 + rng.normal(0, 20.0, 600),
            "o3": 30.0 + rng.normal(0, 3.0, 600),
            "temperature_2m": 22.0 + rng.normal(0, 2.0, 600),
            "relative_humidity_2m": 75.0 + rng.normal(0, 5.0, 600),
            "surface_pressure": 1012.0 + rng.normal(0, 1.0, 600),
            "precipitation": np.zeros(600),
            "wind_speed_10m": 5.0 + np.abs(rng.normal(0, 1.0, 600)),
            "wind_direction_10m": rng.uniform(0, 360, 600),
            "boundary_layer_height": 400.0 + rng.normal(0, 50.0, 600),
        },
        index=idx,
    )
    # Gây khuyết nhãn gốc tại mốc giờ 450 -> mọi origin t trong [426, 449] không được phép xuất hiện
    missing_ts = idx[450]
    df.loc[missing_ts, "pm2_5"] = np.nan

    store = LeakFreeFeatureStore(base_cfg, feat_cfg)
    bundle = store.build_splits(df, train_end=idx[350], val_end=idx[500], sequence_lookback=72, horizon=24)
    forbidden = pd.date_range(idx[426], idx[449], freq="1h")
    assert len(bundle.val_origins.intersection(forbidden)) == 0


def test_seasonal_expanding_cv_strict_embargo() -> None:
    splitter = SeasonalExpandingCVSplitter(horizon_hours=24)
    folds = splitter.get_folds()
    assert len(folds) == 4

    all_origins = pd.date_range("2023-01-10", "2026-10-25", freq="1h")
    h_delta = pd.Timedelta(hours=24)
    for fold in folds:
        tr, va = splitter.split_origins(all_origins, fold)
        assert len(tr) > 0 and len(va) > 0
        assert tr.max() + h_delta <= fold.train_end
        assert va.min() > fold.train_end + h_delta
        assert va.max() + h_delta <= fold.val_end


def test_four_axis_metrics_and_diebold_mariano() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.uniform(20.0, 180.0, size=(200, 24))
    pred_good = y_true + rng.normal(0, 3.0, size=(200, 24))
    pred_bad = y_true + rng.normal(0, 15.0, size=(200, 24))

    scale = compute_seasonal_naive_scale(y_true[:, 0], season_period=24)
    res = evaluate_forecast(
        y_true=y_true,
        y_pred=pred_good,
        mase_scale=scale,
        key_horizons=(1, 6, 12, 24),
        spike_thresholds=(55.4, 150.4),
        p90_threshold=float(np.percentile(y_true, 90)),
        quantile_preds={0.1: pred_good - 4.0, 0.5: pred_good, 0.9: pred_good + 4.0},
    )
    assert res["MAE_All"] < 5.0
    assert 0.0 <= res["F1_ge_55_4"] <= 1.0
    assert 0.0 <= res["PICP_80"] <= 1.0
    assert res["Pinball_Mean"] > 0.0

    dm = diebold_mariano_test(y_true, pred_good, pred_bad, horizon=24, loss="mae", model_a_name="good", model_b_name="bad")
    assert dm.dm_stat < 0.0
    assert dm.p_value < 0.01
    assert dm.better_model == "good"

    adj = holm_bonferroni_correction([0.001, 0.04, 0.20])
    assert adj[0] == pytest.approx(0.003)
    assert adj[1] == pytest.approx(0.08)
    assert adj[2] == pytest.approx(0.20)


def test_seasonal_naive_forecaster_causality() -> None:
    obs, _ = load_frozen_track_a(verify_checksum=True)
    base_cfg = load_base_config()
    feat_cfg = load_feature_config()
    sub = obs.iloc[:800]
    store = LeakFreeFeatureStore(base_cfg, feat_cfg)
    bundle = store.build_splits(sub, train_end=sub.index[450], val_end=sub.index[650], sequence_lookback=72, horizon=24)

    model = SeasonalNaiveForecaster(horizon=24, season_period=24).fit(bundle, bundle.train_origins)
    out = model.predict(bundle, bundle.val_origins[:10])
    assert out.y_pred.shape == (10, 24)
    # Bước h=24 tại origin t phải đúng bằng pm2_5 tại t (t + 24 - 24 = t)
    expected_h24 = bundle.imputed_df.loc[bundle.val_origins[:10], "pm2_5"].to_numpy()
    np.testing.assert_allclose(out.y_pred[:, 23], expected_h24, atol=0.0)
