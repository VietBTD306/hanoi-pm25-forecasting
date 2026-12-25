"""Hệ thống Metrics 4 trục cho Benchmark PM2.5: Point, Extreme/Spike, Probabilistic & Efficiency."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def compute_seasonal_naive_scale(y_train: np.ndarray, season_period: int = 24) -> float:
    """Tính mẫu số MASE = MAE của Seasonal Naive (t - m) trên tập Train."""
    y = np.asarray(y_train, dtype=np.float64).ravel()
    if len(y) <= season_period:
        raise ValueError("Chuỗi Train quá ngắn để tính mẫu số MASE.")
    diffs = np.abs(y[season_period:] - y[:-season_period])
    valid = diffs[np.isfinite(diffs)]
    scale = float(np.mean(valid)) if len(valid) > 0 else 1.0
    return max(scale, 1e-8)


def point_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mase_scale: float | None = None,
) -> dict[str, float]:
    """Tính MAE, RMSE, sMAPE (%) và MASE (tự động bỏ qua các vị trí y_true bị NaN)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(mask):
        return {"MAE": np.nan, "RMSE": np.nan, "sMAPE": np.nan, "MASE": np.nan, "R2": np.nan}

    yt_v = yt[mask]
    yp_v = yp[mask]
    err = yp_v - yt_v
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = np.abs(yt_v) + np.abs(yp_v)
    smape = float(np.mean(np.where(denom > 1e-8, 200.0 * np.abs(err) / denom, 0.0)))
    mase = float(mae / mase_scale) if (mase_scale is not None and mase_scale > 0) else np.nan
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt_v - np.mean(yt_v)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else np.nan
    return {"MAE": mae, "RMSE": rmse, "sMAPE": smape, "MASE": mase, "R2": r2}


def spike_detection_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Tính Precision, Recall, F1 và CSI (Critical Success Index) tại ngưỡng PM2.5 cực đoan."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(mask):
        return {"Precision": np.nan, "Recall": np.nan, "F1": np.nan, "CSI": np.nan, "Support": 0.0}

    t_pos = yt[mask] >= threshold
    p_pos = yp[mask] >= threshold
    tp = int(np.sum(t_pos & p_pos))
    fp = int(np.sum(~t_pos & p_pos))
    fn = int(np.sum(t_pos & ~p_pos))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    return {
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "CSI": float(csi),
        "Support": float(np.sum(t_pos)),
    }


def probabilistic_metrics(
    y_true: np.ndarray,
    quantile_preds: dict[float, np.ndarray],
) -> dict[str, float]:
    """Tính Pinball Loss, Weighted Quantile Loss (wQL), PICP_80 và MPIW_80."""
    yt = np.asarray(y_true, dtype=np.float64)
    pinballs: list[float] = []
    wqls: list[float] = []

    for q, qp_raw in sorted(quantile_preds.items()):
        qp = np.asarray(qp_raw, dtype=np.float64)
        mask = np.isfinite(yt) & np.isfinite(qp)
        if not np.any(mask):
            continue
        diff = yt[mask] - qp[mask]
        loss = np.maximum(q * diff, (q - 1.0) * diff)
        pinballs.append(float(np.mean(loss)))
        denom = float(np.sum(np.abs(yt[mask])))
        if denom > 1e-8:
            wqls.append(float(2.0 * np.sum(loss) / denom))

    res: dict[str, float] = {
        "Pinball_Mean": float(np.mean(pinballs)) if pinballs else np.nan,
        "wQL_Mean": float(np.mean(wqls)) if wqls else np.nan,
    }
    if 0.1 in quantile_preds and 0.9 in quantile_preds:
        q10 = np.asarray(quantile_preds[0.1], dtype=np.float64)
        q90 = np.asarray(quantile_preds[0.9], dtype=np.float64)
        mask = np.isfinite(yt) & np.isfinite(q10) & np.isfinite(q90)
        if np.any(mask):
            covered = (yt[mask] >= q10[mask]) & (yt[mask] <= q90[mask])
            res["PICP_80"] = float(np.mean(covered))
            res["MPIW_80"] = float(np.mean(q90[mask] - q10[mask]))
    return res


def evaluate_forecast(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mase_scale: float | None = None,
    key_horizons: Sequence[int] = (1, 6, 12, 24),
    spike_thresholds: Sequence[float] = (55.4, 150.4),
    p90_threshold: float | None = None,
    quantile_preds: dict[float, np.ndarray] | None = None,
) -> dict[str, float]:
    """
    Đánh giá toàn diện ma trận dự báo đa bước `(N_origins, H)`:
    - Trục 1: Point Accuracy (All + từng horizon trọng điểm)
    - Trục 2: Extreme-Event / Spike Detection (AQI 55.4, 150.4 & Peak_MAE_P90)
    - Trục 3: Probabilistic (nếu cung cấp quantile_preds)
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Kích thước không khớp: y_true={yt.shape} vs y_pred={yp.shape}")

    out: dict[str, float] = {}
    overall = point_metrics(yt, yp, mase_scale=mase_scale)
    for k, v in overall.items():
        out[f"{k}_All"] = v

    # Per-horizon point metrics
    horizon = yt.shape[1] if yt.ndim == 2 else 1
    if yt.ndim == 2:
        for h in key_horizons:
            if 1 <= h <= horizon:
                hm = point_metrics(yt[:, h - 1], yp[:, h - 1], mase_scale=mase_scale)
                out[f"MAE_h{h}"] = hm["MAE"]
                out[f"RMSE_h{h}"] = hm["RMSE"]

    # Extreme-event / Spike detection
    for thr in spike_thresholds:
        tag = str(thr).replace(".", "_")
        sm = spike_detection_metrics(yt, yp, threshold=thr)
        out[f"Precision_ge_{tag}"] = sm["Precision"]
        out[f"Recall_ge_{tag}"] = sm["Recall"]
        out[f"F1_ge_{tag}"] = sm["F1"]
        out[f"CSI_ge_{tag}"] = sm["CSI"]

    # Peak Magnitude MAE on >= P90 hours
    if p90_threshold is not None:
        peak_mask = np.isfinite(yt) & np.isfinite(yp) & (yt >= p90_threshold)
        out["Peak_MAE_P90"] = float(np.mean(np.abs(yp[peak_mask] - yt[peak_mask]))) if np.any(peak_mask) else np.nan

    # Probabilistic metrics
    if quantile_preds:
        pm = probabilistic_metrics(yt, quantile_preds)
        out.update(pm)

    return out
