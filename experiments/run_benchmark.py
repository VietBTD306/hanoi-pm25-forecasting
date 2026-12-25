"""CLI chạy Benchmark 6 Mô hình Cốt lõi trên Frozen Track A (Strict Temporal Split: Train / Val / Test 12m)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pm25_hanoi.config import EXPERIMENTS_DIR, load_base_config, load_feature_config
from pm25_hanoi.data import load_frozen_track_a
from pm25_hanoi.evaluation import (
    compute_seasonal_naive_scale,
    diebold_mariano_test,
    evaluate_forecast,
)
from pm25_hanoi.features.pipeline import LeakFreeFeatureStore
from pm25_hanoi.models import MODEL_REGISTRY

SEASON_MONTHS: dict[str, tuple[int, ...]] = {
    "Winter (NDJ)": (11, 12, 1),
    "Spring (FMA)": (2, 3, 4),
    "Summer (MJJ)": (5, 6, 7),
    "Autumn (ASO)": (8, 9, 10),
}


def run_benchmark(
    model_names: list[str],
    horizon: int = 24,
    include_future_weather: bool = True,
    seed: int = 42,
    output_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    base_cfg = load_base_config()
    feat_cfg = load_feature_config()
    obs_df, fc_df = load_frozen_track_a(verify_checksum=True)

    out_root = output_dir or (EXPERIMENTS_DIR / "results" / f"test12m_h{horizon}")
    out_root.mkdir(parents=True, exist_ok=True)

    store = LeakFreeFeatureStore(base_cfg, feat_cfg)
    bundle = store.build_splits(
        obs_df,
        train_end=base_cfg.splits.train_end,
        val_end=base_cfg.splits.val_end,
        sequence_lookback=base_cfg.forecast.lookback_hours,
        horizon=horizon,
        weather_forecasts_df=fc_df if include_future_weather else None,
        include_future_weather=include_future_weather,
    )

    tr_origins = bundle.train_origins
    va_origins = bundle.val_origins
    te_origins = bundle.test_origins

    y_train_series = bundle.imputed_df.loc[:tr_origins.max(), "pm2_5"].to_numpy(dtype=np.float64)
    mase_scale = compute_seasonal_naive_scale(y_train_series, season_period=24)
    y_test_true = bundle.y_targets.loc[te_origins].to_numpy(dtype=np.float64)
    key_steps = base_cfg.forecast.key_horizons

    overall_rows: list[dict] = []
    seasonal_rows: list[dict] = []
    baseline_preds: np.ndarray | None = None

    for mname in model_names:
        if mname not in MODEL_REGISTRY:
            raise ValueError(f"Mô hình chưa đăng ký: {mname}. Có sẵn: {list(MODEL_REGISTRY.keys())}")
        cls = MODEL_REGISTRY[mname]
        model = cls(horizon=horizon, seed=seed)
        model.fit(bundle, train_origins=tr_origins, val_origins=va_origins)
        out = model.predict(bundle, origins=te_origins)

        if mname == "seasonal_naive" and baseline_preds is None:
            baseline_preds = out.y_pred

        metrics = evaluate_forecast(
            y_true=y_test_true,
            y_pred=out.y_pred,
            mase_scale=mase_scale,
            key_horizons=key_steps,
            spike_thresholds=(55.4,),
        )

        dm_p = np.nan
        if baseline_preds is not None and mname != "seasonal_naive":
            dm = diebold_mariano_test(
                y_true=y_test_true,
                pred_a=out.y_pred,
                pred_b=baseline_preds,
                horizon=horizon,
                loss="mae",
                model_a_name=mname,
                model_b_name="seasonal_naive",
            )
            dm_p = dm.p_value

        overall_rows.append(
            {
                "model": model.name,
                "family": model.family,
                "MAE_All": metrics["MAE_All"],
                "RMSE_All": metrics["RMSE_All"],
                "MASE_All": metrics["MASE_All"],
                "MAE_h1": metrics["MAE_h1"],
                "MAE_h6": metrics["MAE_h6"],
                "MAE_h12": metrics["MAE_h12"],
                "MAE_h24": metrics["MAE_h24"],
                "F1_ge_55_4": metrics["F1_ge_55_4"],
                "dm_p_vs_naive": dm_p,
                "train_time_s": round(out.train_time_s, 3),
                "infer_latency_ms": round(out.infer_latency_ms, 4),
            }
        )

        # Phân rã sai số theo 4 mùa trên tập Test 12 tháng
        months = te_origins.month
        for season_name, m_tuple in SEASON_MONTHS.items():
            mask = np.isin(months, m_tuple)
            sm = evaluate_forecast(
                y_true=y_test_true[mask],
                y_pred=out.y_pred[mask],
                mase_scale=mase_scale,
                key_horizons=(24,),
                spike_thresholds=(55.4,),
            )
            seasonal_rows.append(
                {
                    "model": model.name,
                    "season": season_name,
                    "n_origins": int(mask.sum()),
                    "MAE_All": sm["MAE_All"],
                    "RMSE_All": sm["RMSE_All"],
                    "MASE_All": sm["MASE_All"],
                    "F1_ge_55_4": sm["F1_ge_55_4"],
                }
            )

    df_overall = pd.DataFrame(overall_rows)
    df_seasonal = pd.DataFrame(seasonal_rows)
    df_overall.to_csv(out_root / "test12m_leaderboard.csv", index=False)
    df_seasonal.to_csv(out_root / "test12m_by_season.csv", index=False)
    (out_root / "summary.json").write_text(
        json.dumps({"overall": overall_rows, "by_season": seasonal_rows}, indent=2, default=str),
        encoding="utf-8",
    )
    return df_overall, df_seasonal


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 6 Mô hình Cốt lõi trên Track A (168h -> 24h)")
    parser.add_argument("--models", nargs="+", default=["seasonal_naive"])
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--no-future-weather", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df_overall, df_seasonal = run_benchmark(
        model_names=args.models,
        horizon=args.horizon,
        include_future_weather=not args.no_future_weather,
        seed=args.seed,
    )
    print("\n=== TỔNG HỢP TRÊN TẬP TEST 12 THÁNG (2025-11 -> 2026-10) ===")
    print(df_overall.to_string(index=False))
    print("\n=== PHÂN RÃ THEO 4 MÙA TRÊN TẬP TEST 12 THÁNG ===")
    print(df_seasonal.to_string(index=False))


if __name__ == "__main__":
    main()
