"""
Pipeline thực nghiệm toàn diện (End-to-End, Reproducible, Strict Past-Only Covariates):
1. EDA chuyên sâu + Phân rã STL + ACF/PACF/CCF + Kiểm định tiền mô hình (ADF, KPSS, Ljung-Box, Granger).
2. Huấn luyện & Đánh giá công bằng 4 nhóm mô hình (7 mô hình) trên cùng 364 gốc Test (8.736 giờ, 4 mùa):
   - Baseline: Naive (Persistence), Moving Average (24h), Seasonal Naive (24h)
   - Machine Learning: LightGBM (Direct 24h + Quantile)
   - Transformer: PatchTST, iTransformer (PyTorch, Past-Only Covariates)
   - Foundation Model: Chronos-T5-Tiny (Zero-Shot, Probabilistic)
3. Chẩn đoán phần dư (Ljung-Box, Jarque-Bera, Shapiro-Wilk), Kiểm định Diebold-Mariano + Holm-Bonferroni.
4. Tự động xuất toàn bộ log JSON, CSV, bảng LaTeX (.tex) và biểu đồ độ phân giải cao (.pdf/.png) vào `report/`.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.tsa.stattools import acf

from pm25_hanoi.analysis.eda_and_stats import run_full_eda_and_stats
from pm25_hanoi.config import EXPERIMENTS_DIR, PROJECT_ROOT, load_base_config, load_feature_config
from pm25_hanoi.data import load_frozen_track_a
from pm25_hanoi.evaluation import (
    compute_seasonal_naive_scale,
    diebold_mariano_test,
    evaluate_forecast,
    holm_bonferroni_correction,
    residual_diagnostics,
)
from pm25_hanoi.features.pipeline import LeakFreeFeatureStore
from pm25_hanoi.models import MODEL_REGISTRY

SEASON_MONTHS: dict[str, tuple[int, ...]] = {
    "Winter (NDJ)": (11, 12, 1),
    "Spring (FMA)": (2, 3, 4),
    "Summer (MJJ)": (5, 6, 7),
    "Autumn (ASO)": (8, 9, 10),
}

DISPLAY_NAMES: dict[str, str] = {
    "naive": "Naive (Persistence)",
    "moving_average": "Moving Avg (24h)",
    "seasonal_naive": "Seasonal Naive (24h)",
    "lightgbm": "LightGBM (Direct)",
    "patchtst": "PatchTST",
    "itransformer": "iTransformer",
    "chronos": "Chronos-T5-Tiny (ZS)",
}

COLORS: dict[str, str] = {
    "naive": "#94A3B8",
    "moving_average": "#64748B",
    "seasonal_naive": "#475569",
    "lightgbm": "#B71C1C",
    "patchtst": "#1D4ED8",
    "itransformer": "#0F766E",
    "chronos": "#D97706",
}


def _setup_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig.savefig(fig_dir / f"{stem}.pdf")
    fig.savefig(fig_dir / f"{stem}.png", dpi=300)
    plt.close(fig)


def plot_horizon_curves(
    y_true: np.ndarray,
    preds_map: dict[str, np.ndarray],
    fig_dir: Path,
) -> pd.DataFrame:
    horizons = np.arange(1, y_true.shape[1] + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), sharex=True)
    rows = []

    for key, y_pred in preds_map.items():
        mae_h = np.mean(np.abs(y_true - y_pred), axis=0)
        rmse_h = np.sqrt(np.mean((y_true - y_pred) ** 2, axis=0))
        lw = 2.0 if key in ("lightgbm", "itransformer", "patchtst", "chronos") else 1.2
        ls = "--" if key in ("naive", "moving_average", "seasonal_naive") else "-"
        axes[0].plot(horizons, mae_h, label=DISPLAY_NAMES[key], color=COLORS[key], linewidth=lw, linestyle=ls)
        axes[1].plot(horizons, rmse_h, label=DISPLAY_NAMES[key], color=COLORS[key], linewidth=lw, linestyle=ls)
        for h_idx, h in enumerate(horizons):
            rows.append({"model": key, "horizon": int(h), "MAE": float(mae_h[h_idx]), "RMSE": float(rmse_h[h_idx])})

    axes[0].set_title("(a) Sai số tuyệt đối trung bình (MAE) theo chân trời h")
    axes[0].set_ylabel("MAE (µg/m³)")
    axes[1].set_title("(b) Căn bậc hai sai số toàn phương trung bình (RMSE) theo chân trời h")
    axes[1].set_ylabel("RMSE (µg/m³)")
    for ax in axes:
        ax.set_xlabel("Chân trời dự báo h (giờ)")
        ax.set_xticks([1, 3, 6, 9, 12, 15, 18, 21, 24])
    axes[1].legend(loc="lower right", fontsize=7.8, frameon=True)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig_06_horizon_error_curves")
    return pd.DataFrame(rows)


def plot_seasonal_performance(df_seasonal: pd.DataFrame, fig_dir: Path) -> None:
    df_plot = df_seasonal.copy()
    df_plot["Model"] = df_plot["model_key"].map(DISPLAY_NAMES)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    sns.barplot(
        data=df_plot,
        x="season",
        y="MAE_All",
        hue="Model",
        palette={DISPLAY_NAMES[k]: v for k, v in COLORS.items()},
        ax=axes[0],
    )
    axes[0].set_title("(a) MAE theo 4 mùa trên tập Test 12 tháng")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("MAE (µg/m³)")
    axes[0].legend_.remove()

    sns.barplot(
        data=df_plot,
        x="season",
        y="F1_ge_55_4",
        hue="Model",
        palette={DISPLAY_NAMES[k]: v for k, v in COLORS.items()},
        ax=axes[1],
    )
    axes[1].set_title("(b) F1 cảnh báo ngưỡng Xấu (≥ 55,4 µg/m³) theo mùa")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("F1-Score")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend(loc="lower left", fontsize=7.3, ncol=2, frameon=True)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig_07_seasonal_performance")


def plot_dm_heatmap(dm_df: pd.DataFrame, model_keys: list[str], fig_dir: Path) -> None:
    n = len(model_keys)
    mat = np.zeros((n, n), dtype=np.float64)
    ann = np.full((n, n), "", dtype=object)
    idx_map = {k: i for i, k in enumerate(model_keys)}

    for _, r in dm_df.iterrows():
        i, j = idx_map[r["model_a"]], idx_map[r["model_b"]]
        stat_val = float(r["dm_stat"])
        p_adj = float(r["p_holm"])
        sig = "***" if p_adj < 0.001 else ("**" if p_adj < 0.01 else ("*" if p_adj < 0.05 else ""))
        mat[i, j] = stat_val
        mat[j, i] = -stat_val
        ann[i, j] = f"{stat_val:+.1f}{sig}"
        ann[j, i] = f"{-stat_val:+.1f}{sig}"
    for i in range(n):
        ann[i, i] = "—"

    labels = [DISPLAY_NAMES[k] for k in model_keys]
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    sns.heatmap(
        mat,
        annot=ann,
        fmt="",
        cmap="RdBu_r",
        center=0.0,
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.6,
        cbar_kws={"label": "DM-HLN Stat (âm = hàng tốt hơn cột)"},
        ax=ax,
    )
    ax.set_title("Ma trận kiểm định Diebold-Mariano (MAE Loss, hiệu chỉnh Holm-Bonferroni)", fontsize=10)
    plt.xticks(rotation=25, ha="right", fontsize=8.2)
    plt.yticks(rotation=0, fontsize=8.2)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig_08_dm_heatmap")


def plot_residual_diagnostics(
    best_key: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    origins: pd.DatetimeIndex,
    fig_dir: Path,
) -> None:
    # Phần dư 1-step-ahead (h=1) không chồng lấp theo thời gian (364 điểm) và toàn chuỗi 24h nối tiếp (8.736 giờ)
    res_h1 = (y_true[:, 0] - y_pred[:, 0]).astype(np.float64)
    res_full = (y_true - y_pred).ravel().astype(np.float64)

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.6))
    # (a) Residual h=1 theo thời gian
    ax = axes[0, 0]
    ax.plot(origins, res_h1, color="#1D4ED8", linewidth=0.85, alpha=0.85)
    ax.axhline(0.0, color="#B71C1C", linestyle="--", linewidth=1.0)
    ax.set_title(f"(a) Phần dư bước h=1 theo thời gian — {DISPLAY_NAMES[best_key]}")
    ax.set_ylabel("e_t = Y - Ŷ (µg/m³)")
    ax.tick_params(axis="x", rotation=20)

    # (b) Phân phối phần dư h=1 so với chuẩn
    ax = axes[0, 1]
    sns.histplot(res_h1, bins=35, stat="density", color="#0F766E", alpha=0.55, ax=ax, label="Thực nghiệm")
    xs = np.linspace(res_h1.min(), res_h1.max(), 200)
    ax.plot(xs, stats.norm.pdf(xs, res_h1.mean(), res_h1.std(ddof=1)), color="#B71C1C", linewidth=1.5, label="Phân phối Chuẩn")
    ax.set_title("(b) Phân phối phần dư h=1 so với đường cong Chuẩn")
    ax.set_xlabel("Phần dư (µg/m³)")
    ax.legend(fontsize=8)

    # (c) Q-Q plot
    ax = axes[1, 0]
    (osm, osr), (slope, intercept, _) = stats.probplot(res_h1, dist="norm")
    ax.scatter(osm, osr, s=12, color="#1E293B", alpha=0.7)
    ax.plot(osm, slope * osm + intercept, color="#B71C1C", linewidth=1.3)
    ax.set_title("(c) Biểu đồ Q-Q phần dư h=1 so với chuẩn tắc N(0,1)")
    ax.set_xlabel("Phân vị lý thuyết")
    ax.set_ylabel("Phân vị thực nghiệm")

    # (d) ACF của phần dư h=1 và phần dư nối tiếp 24h
    ax = axes[1, 1]
    nlags = 36
    acf_h1 = acf(res_h1, nlags=nlags, fft=True)
    lags = np.arange(nlags + 1)
    conf = 1.96 / np.sqrt(len(res_h1))
    ax.vlines(lags, 0, acf_h1, color="#B71C1C", linewidth=1.1)
    ax.scatter(lags, acf_h1, color="#B71C1C", s=14)
    ax.axhline(0, color="#1E293B", linewidth=0.8)
    ax.axhline(conf, color="#64748B", linestyle="--", linewidth=0.9, label="±1,96/√N")
    ax.axhline(-conf, color="#64748B", linestyle="--", linewidth=0.9)
    ax.set_title("(d) ACF của phần dư h=1 (kiểm tra nhiễu trắng)")
    ax.set_xlabel("Độ trễ (ngày)")
    ax.set_ylabel("ACF")
    ax.legend(fontsize=8)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig_09_residual_diagnostics")


def plot_episode_case_study(
    y_true: np.ndarray,
    preds_map: dict[str, np.ndarray],
    quantiles_map: dict[str, dict[float, np.ndarray]],
    origins: pd.DatetimeIndex,
    fig_dir: Path,
) -> dict[str, str]:
    # Chọn cửa sổ 7 ngày liên tiếp (7 origins cách 24h) có đỉnh PM2.5 cao nhất trong tập Test
    daily_peaks = y_true.max(axis=1)
    peak_idx = int(np.argmax(daily_peaks))
    start_i = max(0, peak_idx - 2)
    end_i = min(len(origins), start_i + 7)
    start_i = max(0, end_i - 7)

    times = []
    for i in range(start_i, end_i):
        t0 = origins[i]
        times.extend(pd.date_range(t0 + pd.Timedelta(hours=1), periods=y_true.shape[1], freq="1h"))
    time_idx = pd.DatetimeIndex(times)

    actual_seq = y_true[start_i:end_i].ravel()
    fig, ax = plt.subplots(figsize=(11.2, 4.3))
    ax.plot(time_idx, actual_seq, color="#0F172A", linewidth=1.8, label="Thực đo PM2.5", zorder=5)
    ax.axhline(55.4, color="#B71C1C", linestyle=":", linewidth=1.1, label="Ngưỡng Xấu (55,4 µg/m³)")

    for key in ("seasonal_naive", "lightgbm", "itransformer", "patchtst", "chronos"):
        if key not in preds_map:
            continue
        seq = preds_map[key][start_i:end_i].ravel()
        ls = "--" if key == "seasonal_naive" else "-"
        lw = 1.45 if key != "seasonal_naive" else 1.0
        ax.plot(time_idx, seq, label=DISPLAY_NAMES[key], color=COLORS[key], linewidth=lw, linestyle=ls, alpha=0.9)

    if "chronos" in quantiles_map and 0.1 in quantiles_map["chronos"] and 0.9 in quantiles_map["chronos"]:
        q10 = quantiles_map["chronos"][0.1][start_i:end_i].ravel()
        q90 = quantiles_map["chronos"][0.9][start_i:end_i].ravel()
        ax.fill_between(time_idx, q10, q90, color=COLORS["chronos"], alpha=0.14, label="Chronos [P10–P90]")

    ax.set_title(
        f"Nghiên cứu tình huống đợt ô nhiễm đỉnh mùa Đông ({time_idx[0].strftime('%Y-%m-%d')} → {time_idx[-1].strftime('%Y-%m-%d')})"
    )
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_xlabel("Thời gian")
    ax.legend(loc="upper right", ncol=3, fontsize=7.8, frameon=True)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig_10_episode_case_study")
    return {
        "episode_start": str(time_idx[0]),
        "episode_end": str(time_idx[-1]),
        "episode_peak_pm25": float(actual_seq.max()),
    }


def run_full_study(test_stride: int = 24, seed: int = 42) -> None:
    _setup_style()
    out_dir = EXPERIMENTS_DIR / "results" / "past_only_h24"
    fig_dir = PROJECT_ROOT / "report" / "figures"
    table_dir = PROJECT_ROOT / "report" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    print("=== [1/4] Chạy EDA chuyên sâu & Kiểm định thống kê tiền mô hình ===")
    eda_summary = run_full_eda_and_stats(out_dir=out_dir, fig_dir=fig_dir, table_dir=table_dir)
    print(f"Hoàn thành EDA trên {eda_summary['n_total_hours']} giờ (Train: {eda_summary['n_train_hours']} giờ).")

    print("\n=== [2/4] Xây dựng SplitBundle chuẩn Past-Only Covariates (không dùng dự báo tương lai) ===")
    base_cfg = load_base_config()
    feat_cfg = load_feature_config()
    obs_df, _ = load_frozen_track_a(verify_checksum=True)

    horizon = base_cfg.forecast.horizon
    lookback = base_cfg.forecast.lookback_hours
    store = LeakFreeFeatureStore(base_cfg, feat_cfg)
    bundle = store.build_splits(
        obs_df,
        train_end=base_cfg.splits.train_end,
        val_end=base_cfg.splits.val_end,
        sequence_lookback=lookback,
        horizon=horizon,
        weather_forecasts_df=None,
        include_future_weather=False,
    )

    tr_origins = bundle.train_origins
    va_origins = bundle.val_origins
    te_origins_all = bundle.test_origins
    te_origins = te_origins_all[::test_stride]

    print(
        f"Origins — Train: {len(tr_origins)} | Val: {len(va_origins)} | "
        f"Test (stride={test_stride}h): {len(te_origins)} gốc (= {len(te_origins) * horizon} điểm giờ, phủ 4 mùa)"
    )

    y_train_series = bundle.imputed_df.loc[: tr_origins.max(), "pm2_5"].to_numpy(dtype=np.float64)
    mase_scale = compute_seasonal_naive_scale(y_train_series, season_period=24)
    y_test_true = bundle.y_targets.loc[te_origins].to_numpy(dtype=np.float64)
    p90_train = float(np.percentile(y_train_series, 90))
    key_steps = base_cfg.forecast.key_horizons

    model_specs: list[tuple[str, dict]] = [
        ("naive", {}),
        ("moving_average", {"window": 24}),
        ("seasonal_naive", {"season_period": 24}),
        ("lightgbm", {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31}),
        ("patchtst", {"lookback": lookback, "patch_len": 16, "stride": 8, "d_model": 64, "n_heads": 4, "n_layers": 2, "epochs": 18, "batch_size": 128, "train_stride": 2}),
        ("itransformer", {"lookback": lookback, "d_model": 64, "n_heads": 4, "n_layers": 2, "epochs": 18, "batch_size": 128, "train_stride": 2}),
        ("chronos", {"lookback": lookback, "model_id": "amazon/chronos-t5-tiny", "num_samples": 20, "batch_size": 32}),
    ]

    overall_rows: list[dict] = []
    seasonal_rows: list[dict] = []
    resid_rows: list[dict] = []
    preds_map: dict[str, np.ndarray] = {}
    quantiles_map: dict[str, dict[float, np.ndarray]] = {}

    print("\n=== [3/4] Huấn luyện & Đánh giá 4 nhóm mô hình (7 mô hình) ===")
    for mkey, kwargs in model_specs:
        print(f"-> Đang chạy: {DISPLAY_NAMES[mkey]} ({mkey})...")
        cls = MODEL_REGISTRY[mkey]
        model = cls(horizon=horizon, seed=seed, **kwargs)
        model.fit(bundle, train_origins=tr_origins, val_origins=va_origins)
        out = model.predict(bundle, origins=te_origins)

        preds_map[mkey] = out.y_pred
        if out.quantiles:
            quantiles_map[mkey] = out.quantiles

        metrics = evaluate_forecast(
            y_true=y_test_true,
            y_pred=out.y_pred,
            mase_scale=mase_scale,
            key_horizons=key_steps,
            spike_thresholds=(55.4,),
            p90_threshold=p90_train,
            quantile_preds=out.quantiles if out.quantiles else None,
        )

        overall_rows.append(
            {
                "model_key": mkey,
                "model": DISPLAY_NAMES[mkey],
                "family": model.family,
                "MAE_All": metrics["MAE_All"],
                "RMSE_All": metrics["RMSE_All"],
                "sMAPE_All": metrics["sMAPE_All"],
                "MASE_All": metrics["MASE_All"],
                "R2_All": metrics["R2_All"],
                "MAE_h1": metrics["MAE_h1"],
                "MAE_h6": metrics["MAE_h6"],
                "MAE_h12": metrics["MAE_h12"],
                "MAE_h24": metrics["MAE_h24"],
                "F1_ge_55_4": metrics["F1_ge_55_4"],
                "Peak_MAE_P90": metrics["Peak_MAE_P90"],
                "Pinball_Mean": metrics.get("Pinball_Mean", np.nan),
                "PICP_80": metrics.get("PICP_80", np.nan),
                "train_time_s": round(out.train_time_s, 2),
                "infer_latency_ms": round(out.infer_latency_ms, 3),
            }
        )

        # Phân rã theo 4 mùa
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
                    "model_key": mkey,
                    "model": DISPLAY_NAMES[mkey],
                    "season": season_name,
                    "n_origins": int(mask.sum()),
                    "MAE_All": sm["MAE_All"],
                    "RMSE_All": sm["RMSE_All"],
                    "sMAPE_All": sm["sMAPE_All"],
                    "MASE_All": sm["MASE_All"],
                    "R2_All": sm["R2_All"],
                    "F1_ge_55_4": sm["F1_ge_55_4"],
                }
            )

        # Chẩn đoán phần dư (trên bước h=1 không chồng lấp: 364 điểm; và trên toàn bộ 8.736 giờ nối tiếp)
        res_h1 = y_test_true[:, 0] - out.y_pred[:, 0]
        res_all = (y_test_true - out.y_pred).ravel()
        diag_h1 = residual_diagnostics(res_h1, model_name=DISPLAY_NAMES[mkey], lags=(6, 12, 24, 48))
        diag_all = residual_diagnostics(res_all, model_name=DISPLAY_NAMES[mkey], lags=(6, 12, 24, 48))
        resid_rows.append(
            {
                "model_key": mkey,
                "model": DISPLAY_NAMES[mkey],
                "h1_n": diag_h1["n_residuals"],
                "h1_mean": diag_h1["mean"],
                "h1_std": diag_h1["std"],
                "h1_skew": diag_h1["skewness"],
                "h1_kurt": diag_h1["excess_kurtosis"],
                "h1_jb_stat": diag_h1["jb_stat"],
                "h1_jb_p": diag_h1["jb_pvalue"],
                "h1_sw_stat": diag_h1["shapiro_stat"],
                "h1_sw_p": diag_h1["shapiro_pvalue"],
                "h1_lb24_stat": diag_h1["lb_stat_lag24"],
                "h1_lb24_p": diag_h1["lb_p_lag24"],
                "all_lb24_stat": diag_all["lb_stat_lag24"],
                "all_lb24_p": diag_all["lb_p_lag24"],
            }
        )

    df_overall = pd.DataFrame(overall_rows).sort_values("MAE_All", ascending=True).reset_index(drop=True)
    df_seasonal = pd.DataFrame(seasonal_rows)
    df_resid = pd.DataFrame(resid_rows)

    print("\n=== [4/4] Kiểm định Diebold-Mariano toàn cặp & Xuất biểu đồ + bảng ===")
    model_keys = [k for k, _ in model_specs]
    dm_rows = []
    for ma, mb in combinations(model_keys, 2):
        # So sánh trên chuỗi sai số trung bình mỗi gốc (364 gốc không chồng lấp) và toàn ma trận
        dm_mae = diebold_mariano_test(
            y_true=y_test_true,
            pred_a=preds_map[ma],
            pred_b=preds_map[mb],
            horizon=horizon,
            loss="mae",
            model_a_name=ma,
            model_b_name=mb,
        )
        dm_mse = diebold_mariano_test(
            y_true=y_test_true,
            pred_a=preds_map[ma],
            pred_b=preds_map[mb],
            horizon=horizon,
            loss="mse",
            model_a_name=ma,
            model_b_name=mb,
        )
        dm_rows.append(
            {
                "model_a": ma,
                "model_b": mb,
                "dm_stat": dm_mae.dm_stat,
                "p_value": dm_mae.p_value,
                "mean_mae_diff": dm_mae.mean_loss_diff,
                "better_mae": dm_mae.better_model,
                "dm_stat_mse": dm_mse.dm_stat,
                "p_value_mse": dm_mse.p_value,
            }
        )
    df_dm = pd.DataFrame(dm_rows)
    df_dm["p_holm"] = holm_bonferroni_correction(df_dm["p_value"].tolist())
    df_dm["p_holm_mse"] = holm_bonferroni_correction(df_dm["p_value_mse"].tolist())

    # Lưu CSV vào cả out_dir và report/tables/
    for target_dir in (out_dir, table_dir):
        df_overall.to_csv(target_dir / "leaderboard.csv", index=False)
        df_seasonal.to_csv(target_dir / "by_season.csv", index=False)
        df_resid.to_csv(target_dir / "residual_diagnostics.csv", index=False)
        df_dm.to_csv(target_dir / "diebold_mariano_pairwise.csv", index=False)

    # Xuất biểu đồ đánh giá & phần dư
    df_horizon = plot_horizon_curves(y_test_true, preds_map, fig_dir)
    df_horizon.to_csv(out_dir / "horizon_errors.csv", index=False)
    plot_seasonal_performance(df_seasonal, fig_dir)
    plot_dm_heatmap(df_dm, model_keys, fig_dir)

    best_key = str(df_overall.iloc[0]["model_key"])
    plot_residual_diagnostics(best_key, y_test_true, preds_map[best_key], te_origins, fig_dir)
    episode_info = plot_episode_case_study(y_test_true, preds_map, quantiles_map, te_origins, fig_dir)

    summary_payload = {
        "protocol": {
            "covariate_mode": "past_only_strict",
            "lookback_hours": lookback,
            "horizon_hours": horizon,
            "train_origins": int(len(tr_origins)),
            "val_origins": int(len(va_origins)),
            "test_origins": int(len(te_origins)),
            "test_stride_hours": int(test_stride),
            "test_total_target_hours": int(len(te_origins) * horizon),
            "mase_scale_train": float(mase_scale),
            "p90_threshold_train": float(p90_train),
            "n_tabular_features": int(bundle.x_tab_raw.shape[1]),
            "n_sequence_channels": int(bundle.seq_frame_scaled.shape[1]),
            "best_model": best_key,
            "episode": episode_info,
        },
        "overall": df_overall.to_dict(orient="records"),
        "by_season": df_seasonal.to_dict(orient="records"),
        "residual_diagnostics": df_resid.to_dict(orient="records"),
        "diebold_mariano": df_dm.to_dict(orient="records"),
    }
    (out_dir / "full_study_summary.json").write_text(
        json.dumps(summary_payload, indent=2, default=str), encoding="utf-8"
    )

    print("\n================ BẢNG XẾP HẠNG TỔNG HỢP (PAST-ONLY, TEST 12 THÁNG) ================")
    cols_show = ["model", "family", "MAE_All", "RMSE_All", "sMAPE_All", "MASE_All", "R2_All", "F1_ge_55_4", "train_time_s"]
    print(df_overall[cols_show].to_string(index=False))
    print(f"\nĐã lưu toàn bộ kết quả vào: {out_dir}")
    print(f"Đã lưu 10 biểu đồ vào: {fig_dir}")
    print(f"Đã lưu bảng CSV vào: {table_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy trọn bộ thực nghiệm Past-Only PM2.5 Hà Nội & xuất báo cáo.")
    parser.add_argument("--test-stride", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_full_study(test_stride=args.test_stride, seed=args.seed)


if __name__ == "__main__":
    main()
