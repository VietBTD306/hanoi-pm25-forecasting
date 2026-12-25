"""
EDA chuyên sâu chuỗi thời gian PM2.5 Hà Nội & Hệ thống kiểm định thống kê tiền mô hình hóa.
- Chỉ chạy kiểm định trên tập Train (<= train_end) cho các quyết định mô hình hóa để chống Data Leakage.
- Xuất toàn bộ bảng số liệu (.csv, .json) và biểu đồ độ phân giải cao (.pdf, .png) cho báo cáo LaTeX HUST.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, pacf

from pm25_hanoi.config import BaseProjectConfig, load_base_config
from pm25_hanoi.data import load_frozen_track_a
from pm25_hanoi.evaluation.stat_tests import (
    adf_kpss_stationarity_test,
    granger_causality_summary,
    ljung_box_diagnostics,
)

HUST_RED = "#B71C1C"
HUST_SLATE = "#1E293B"
HUST_BLUE = "#1D4ED8"
HUST_TEAL = "#0F766E"
HUST_AMBER = "#B45309"
HUST_MUTED = "#64748B"


def _setup_plot_style() -> None:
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


def compute_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        s = df[col]
        valid = s.dropna()
        rows.append(
            {
                "variable": col,
                "n_valid": int(len(valid)),
                "missing_pct": float(s.isna().mean() * 100.0),
                "mean": float(valid.mean()),
                "std": float(valid.std(ddof=1)),
                "min": float(valid.min()),
                "q25": float(valid.quantile(0.25)),
                "median": float(valid.median()),
                "q75": float(valid.quantile(0.75)),
                "max": float(valid.max()),
                "skewness": float(stats.skew(valid)),
                "excess_kurtosis": float(stats.kurtosis(valid)),
            }
        )
    return pd.DataFrame(rows)


def compute_aqi_distribution(pm25: pd.Series) -> dict[str, dict[str, float | int]]:
    s = pm25.dropna()
    n = len(s)
    bins = [
        ("Good (<=12.0)", (s <= 12.0)),
        ("Moderate (12.0-35.4]", (s > 12.0) & (s <= 35.4)),
        ("USG (35.4-55.4]", (s > 35.4) & (s <= 55.4)),
        ("Unhealthy (55.4-150.4]", (s > 55.4) & (s <= 150.4)),
        ("Very Unhealthy (>150.4)", (s > 150.4)),
    ]
    out: dict[str, dict[str, float | int]] = {}
    for label, mask in bins:
        cnt = int(mask.sum())
        out[label] = {"count": cnt, "pct": float(cnt / n * 100.0)}
    return out


def compute_past_ccf(y: pd.Series, x: pd.Series, max_lag: int = 48) -> np.ndarray:
    """Tính tương quan chéo nhân quả Corr(X_{t-k}, Y_t) cho k = 0..max_lag."""
    df_pair = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    yv = df_pair["y"].to_numpy(dtype=np.float64)
    xv = df_pair["x"].to_numpy(dtype=np.float64)
    yv = yv - yv.mean()
    xv = xv - xv.mean()
    denom = np.sqrt(np.sum(yv ** 2) * np.sum(xv ** 2))
    corrs = np.zeros(max_lag + 1, dtype=np.float64)
    if denom <= 1e-12:
        return corrs
    for k in range(max_lag + 1):
        if k == 0:
            corrs[k] = float(np.dot(xv, yv) / denom)
        else:
            corrs[k] = float(np.dot(xv[:-k], yv[k:]) / denom)
    return corrs


def plot_overview_splits(
    obs_df: pd.DataFrame, base_cfg: BaseProjectConfig, fig_dir: Path
) -> None:
    daily = obs_df["pm2_5"].resample("1D").agg(["mean", "max"])
    train_end = pd.Timestamp(base_cfg.splits.train_end)
    val_end = pd.Timestamp(base_cfg.splits.val_end)

    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ax.fill_between(
        daily.index, daily["mean"], daily["max"], color="#FCA5A5", alpha=0.35, label="Biên độ đỉnh giờ trong ngày"
    )
    ax.plot(daily.index, daily["mean"], color=HUST_SLATE, linewidth=0.9, label="PM2.5 trung bình ngày")
    ax.axhline(55.4, color=HUST_RED, linestyle="--", linewidth=1.1, label="Ngưỡng AQI Xấu (55,4 µg/m³)")

    ax.axvspan(daily.index.min(), train_end, color="#DBEAFE", alpha=0.22, label="Train (2023–2024)")
    ax.axvspan(train_end, val_end, color="#FEF3C7", alpha=0.28, label="Val (01–10/2025)")
    ax.axvspan(val_end, daily.index.max(), color="#DCFCE7", alpha=0.25, label="Test 12 tháng (11/2025–10/2026)")

    ax.axvline(train_end, color=HUST_BLUE, linestyle=":", linewidth=1.3)
    ax.axvline(val_end, color=HUST_TEAL, linestyle=":", linewidth=1.3)
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_xlabel("Thời gian")
    ax.set_title("Chuỗi thời gian PM2.5 Hà Nội (2023–2026) & Phép chia Strict Temporal Split")
    ax.legend(loc="upper right", ncol=3, fontsize=7.8, frameon=True)
    _save_fig(fig, fig_dir, "fig_01_pm25_overview_splits")


def plot_distribution_and_seasonality(obs_df: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2))

    # (a) Phân bố PM2.5 & các mức cảnh báo AQI
    ax = axes[0, 0]
    pm = obs_df["pm2_5"].dropna()
    q25, med, q75 = pm.quantile([0.25, 0.50, 0.75])
    pct_bad = (pm >= 55.4).mean() * 100.0
    ax.axvspan(0, 35.4, color="#DCFCE7", alpha=0.45, label="Tốt–TB (≤35,4)")
    ax.axvspan(35.4, 55.4, color="#FEF3C7", alpha=0.45, label="Kém (35,4–55,4)")
    ax.axvspan(55.4, pm.max(), color="#FEE2E2", alpha=0.45, label=f"Xấu (≥55,4: {pct_bad:.1f}%)")
    sns.histplot(pm, bins=55, kde=True, color=HUST_BLUE, alpha=0.72, ax=ax)
    ax.axvline(med, color=HUST_TEAL, linestyle="--", linewidth=1.3, label=f"Trung vị = {med:.1f}")
    ax.axvline(55.4, color=HUST_RED, linestyle=":", linewidth=1.4)
    ax.set_title(f"(a) Phân bố PM2.5 (50% tập trung {q25:.1f}–{q75:.1f}, max {pm.max():.1f} µg/m³)")
    ax.set_xlabel("PM2.5 (µg/m³)")
    ax.set_ylabel("Số giờ quan trắc")
    ax.legend(fontsize=7.3, loc="upper right", frameon=True)

    # (b) Chu kỳ theo giờ trong ngày
    ax = axes[0, 1]
    by_hr = obs_df.groupby(obs_df.index.hour)["pm2_5"].agg(
        mean="mean", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75)
    )
    ax.fill_between(by_hr.index, by_hr["q25"], by_hr["q75"], color="#93C5FD", alpha=0.35, label="Khoảng tứ phân vị (IQR)")
    ax.plot(by_hr.index, by_hr["mean"], color=HUST_RED, marker="o", markersize=3.5, linewidth=1.6, label="Trung bình theo giờ")
    ax.set_xticks(range(0, 24, 3))
    ax.set_title("(b) Chu kỳ ngày–đêm (Diurnal Cycle) của PM2.5")
    ax.set_xlabel("Giờ trong ngày (UTC+7)")
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.legend(fontsize=8)

    # (c) Phân bố theo tháng trong năm
    ax = axes[1, 0]
    df_m = obs_df[["pm2_5"]].copy()
    df_m["month"] = df_m.index.month
    sns.boxplot(data=df_m, x="month", y="pm2_5", color="#BFDBFE", fliersize=1.2, linewidth=0.8, ax=ax)
    ax.axhline(55.4, color=HUST_RED, linestyle="--", linewidth=1.0)
    ax.set_title("(c) Tính mùa vụ theo tháng (Đông–Xuân cao, Hè thấp)")
    ax.set_xlabel("Tháng trong năm")
    ax.set_ylabel("PM2.5 (µg/m³)")

    # (d) Tỷ lệ khuyết boundary_layer_height theo tháng
    ax = axes[1, 1]
    blh_miss = obs_df["boundary_layer_height"].isna().resample("ME").mean() * 100.0
    ax.bar(blh_miss.index, blh_miss.values, width=22, color=HUST_AMBER, alpha=0.8)
    ax.set_title("(d) Tỷ lệ khuyết dữ liệu Boundary Layer Height (BLH) theo tháng")
    ax.set_xlabel("Thời gian")
    ax.set_ylabel("Tỷ lệ khuyết (%)")
    ax.tick_params(axis="x", rotation=25)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig_02_pm25_distribution_seasonality")


def plot_stl_decomposition(obs_df: pd.DataFrame, fig_dir: Path) -> dict[str, float]:
    daily = obs_df["pm2_5"].resample("1D").mean().interpolate(method="time")
    stl = STL(daily, period=365, robust=True).fit()

    fig, axes = plt.subplots(4, 1, figsize=(10.2, 6.8), sharex=True)
    components = [
        (daily, "Chuỗi gốc (Daily Mean)", HUST_SLATE),
        (stl.trend, "Xu hướng (Trend)", HUST_BLUE),
        (stl.seasonal, "Mùa vụ năm (Seasonal, m=365 ngày)", HUST_TEAL),
        (stl.resid, "Phần dư (Residual)", HUST_RED),
    ]
    for ax, (ser, title, col) in zip(axes, components):
        ax.plot(ser.index, ser.values, color=col, linewidth=0.95)
        ax.set_ylabel("µg/m³", fontsize=8.5)
        ax.set_title(title, fontsize=9.5, loc="left", fontweight="bold")
    axes[-1].set_xlabel("Thời gian")
    fig.suptitle("Phân rã STL (Seasonal-Trend Decomposition using Loess) của PM2.5 Hà Nội", fontsize=11, y=0.995)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig_03_stl_decomposition")

    # Đo cường độ Trend & Seasonality theo Hyndman & Athanasopoulos (F_T, F_S)
    var_r = float(np.var(stl.resid))
    var_tr = float(np.var(stl.trend + stl.resid))
    var_sr = float(np.var(stl.seasonal + stl.resid))
    ft = max(0.0, 1.0 - var_r / var_tr) if var_tr > 1e-12 else 0.0
    fs = max(0.0, 1.0 - var_r / var_sr) if var_sr > 1e-12 else 0.0
    return {"trend_strength_FT": ft, "seasonal_strength_FS": fs}


def plot_acf_pacf(train_pm25: pd.Series, fig_dir: Path, nlags: int = 72) -> dict[str, float]:
    y = train_pm25.dropna().to_numpy(dtype=np.float64)
    acf_vals = acf(y, nlags=nlags, fft=True)
    pacf_vals = pacf(y, nlags=nlags, method="ywm")
    conf = 1.96 / np.sqrt(len(y))
    lags = np.arange(nlags + 1)

    fig, axes = plt.subplots(2, 1, figsize=(10.0, 5.4), sharex=True)
    for ax, vals, title, color in [
        (axes[0], acf_vals, "Hàm tự tương quan (ACF) của PM2.5 trên tập Train (lag 0–72h)", HUST_BLUE),
        (axes[1], pacf_vals, "Hàm tự tương quan riêng phần (PACF) của PM2.5 trên tập Train (lag 0–72h)", HUST_RED),
    ]:
        ax.vlines(lags, 0, vals, color=color, linewidth=1.2)
        ax.scatter(lags, vals, color=color, s=14, zorder=3)
        ax.axhline(0, color=HUST_SLATE, linewidth=0.8)
        ax.axhline(conf, color=HUST_MUTED, linestyle="--", linewidth=0.9, label="Ngưỡng tin cậy 95% (±1,96/√N)")
        ax.axhline(-conf, color=HUST_MUTED, linestyle="--", linewidth=0.9)
        for m in (24, 48, 72):
            ax.axvline(m, color=HUST_AMBER, linestyle=":", linewidth=0.9, alpha=0.8)
        ax.set_ylabel("Hệ số")
        ax.set_title(title, fontsize=9.8)
        ax.legend(loc="upper right", fontsize=8)
    axes[1].set_xlabel("Độ trễ k (giờ)")
    axes[1].set_xticks(range(0, nlags + 1, 6))
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig_04_acf_pacf")

    return {
        "acf_lag1": float(acf_vals[1]),
        "acf_lag6": float(acf_vals[6]),
        "acf_lag12": float(acf_vals[12]),
        "acf_lag24": float(acf_vals[24]),
        "acf_lag48": float(acf_vals[48]),
        "acf_lag72": float(acf_vals[72]),
        "pacf_lag1": float(pacf_vals[1]),
        "pacf_lag2": float(pacf_vals[2]),
        "pacf_lag24": float(pacf_vals[24]),
        "pacf_lag25": float(pacf_vals[25]),
    }


def plot_ccf_covariates(train_df: pd.DataFrame, fig_dir: Path, max_lag: int = 48) -> dict[str, dict[str, float]]:
    covs = [
        ("pm10", "PM10"),
        ("co", "CO"),
        ("no2", "NO2"),
        ("o3", "O3"),
        ("boundary_layer_height", "BLH (m)"),
        ("wind_speed_10m", "Tốc độ gió 10m"),
        ("relative_humidity_2m", "Độ ẩm 2m (%)"),
        ("temperature_2m", "Nhiệt độ 2m (°C)"),
    ]
    lags = np.arange(max_lag + 1)
    conf = 1.96 / np.sqrt(len(train_df))
    fig, axes = plt.subplots(2, 4, figsize=(12.2, 5.4), sharex=True, sharey=True)
    summary: dict[str, dict[str, float]] = {}

    for ax, (col, label) in zip(axes.ravel(), covs):
        cc = compute_past_ccf(train_df["pm2_5"], train_df[col], max_lag=max_lag)
        best_idx = int(np.argmax(np.abs(cc)))
        summary[col] = {
            "corr_lag0": float(cc[0]),
            "best_lag": best_idx,
            "best_corr": float(cc[best_idx]),
        }
        ax.vlines(lags, 0, cc, color=HUST_TEAL, linewidth=0.9)
        ax.axhline(0, color=HUST_SLATE, linewidth=0.7)
        ax.axhline(conf, color=HUST_MUTED, linestyle="--", linewidth=0.7)
        ax.axhline(-conf, color=HUST_MUTED, linestyle="--", linewidth=0.7)
        ax.scatter([best_idx], [cc[best_idx]], color=HUST_RED, s=22, zorder=4)
        ax.set_title(f"{label} (r0={cc[0]:+.2f}, max@{best_idx}h)", fontsize=8.8)
        ax.set_ylim(-0.65, 1.02)

    for ax in axes[1]:
        ax.set_xlabel("Độ trễ quá khứ k (giờ)")
    axes[0, 0].set_ylabel("CCF(X_{t-k}, Y_t)")
    axes[1, 0].set_ylabel("CCF(X_{t-k}, Y_t)")
    fig.suptitle("Tương quan chéo nhân quả (CCF) giữa biến ngoại sinh quá khứ X_{t-k} và PM2.5(t) (Tập Train)", fontsize=10.5)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig_05_ccf_covariates")
    return summary


def run_full_eda_and_stats(
    out_dir: Path,
    fig_dir: Path,
    table_dir: Path,
) -> dict[str, object]:
    """Chạy trọn bộ EDA + Kiểm định thống kê tiền mô hình hóa và xuất kết quả."""
    _setup_plot_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = load_base_config()
    obs_df, _ = load_frozen_track_a(verify_checksum=True)
    train_cutoff = pd.Timestamp(base_cfg.splits.train_end)
    train_df = obs_df.loc[:train_cutoff].copy()

    # 1. Thống kê mô tả & AQI
    desc_df = compute_descriptive_stats(obs_df)
    desc_df.to_csv(table_dir / "descriptive_stats.csv", index=False)
    aqi_dist = compute_aqi_distribution(obs_df["pm2_5"])

    # 2. Biểu đồ EDA & STL & ACF/PACF & CCF
    plot_overview_splits(obs_df, base_cfg, fig_dir)
    plot_distribution_and_seasonality(obs_df, fig_dir)
    stl_strength = plot_stl_decomposition(obs_df, fig_dir)
    acf_summary = plot_acf_pacf(train_df["pm2_5"], fig_dir, nlags=72)
    ccf_summary = plot_ccf_covariates(train_df, fig_dir, max_lag=48)

    # 3. Kiểm định tính dừng ADF + KPSS (trên tập Train để nhất quán chống rò rỉ)
    pm25_tr = train_df["pm2_5"].dropna()
    stationarity_rows = [
        adf_kpss_stationarity_test(pm25_tr.to_numpy(), name="pm2_5 (raw)"),
        adf_kpss_stationarity_test(pm25_tr.diff(1).dropna().to_numpy(), name="pm2_5 (diff 1h)"),
        adf_kpss_stationarity_test(pm25_tr.diff(24).dropna().to_numpy(), name="pm2_5 (diff 24h)"),
    ]
    for col in [
        "pm10",
        "no2",
        "co",
        "o3",
        "boundary_layer_height",
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m",
        "surface_pressure",
    ]:
        s = train_df[col].dropna()
        stationarity_rows.append(adf_kpss_stationarity_test(s.to_numpy(), name=f"{col} (raw)"))
    stat_df = pd.DataFrame(stationarity_rows)
    stat_df.to_csv(table_dir / "stationarity_adf_kpss.csv", index=False)

    # 4. Kiểm định Ljung-Box tiền mô hình
    lb_raw = ljung_box_diagnostics(pm25_tr.to_numpy(), lags=(6, 12, 24, 48, 168))
    lb_diff1 = ljung_box_diagnostics(pm25_tr.diff(1).dropna().to_numpy(), lags=(6, 12, 24, 48, 168))
    lb_rows = [{"series": "pm2_5 (raw)", **r} for r in lb_raw] + [
        {"series": "pm2_5 (diff 1h)", **r} for r in lb_diff1
    ]
    pd.DataFrame(lb_rows).to_csv(table_dir / "ljung_box_premodel.csv", index=False)

    # 5. Kiểm định Granger Causality (trên chuỗi sai phân bậc 1 đã dừng)
    granger_rows: list[dict[str, object]] = []
    for col in [
        "pm10",
        "no2",
        "co",
        "o3",
        "boundary_layer_height",
        "wind_speed_10m",
        "relative_humidity_2m",
        "temperature_2m",
        "surface_pressure",
    ]:
        granger_rows.extend(
            granger_causality_summary(
                y=train_df["pm2_5"].to_numpy(),
                x=train_df[col].to_numpy(),
                x_name=col,
                lags=(1, 6, 12, 24),
                diff_order=1,
            )
        )
    pd.DataFrame(granger_rows).to_csv(table_dir / "granger_causality.csv", index=False)

    payload = {
        "n_total_hours": int(len(obs_df)),
        "n_train_hours": int(len(train_df)),
        "aqi_distribution": aqi_dist,
        "stl_strength": stl_strength,
        "acf_pacf_summary": acf_summary,
        "ccf_summary": ccf_summary,
        "stationarity": stationarity_rows,
        "ljung_box_premodel": lb_rows,
        "granger_causality": granger_rows,
    }
    (out_dir / "eda_and_stats.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
