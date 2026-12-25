"""Tiện ích nạp bộ dữ liệu tĩnh đóng băng (Frozen Track A), căn lưới 1h và tổng hợp 1D."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pm25_hanoi.config import DATA_DIR

FROZEN_V1_DIR = DATA_DIR / "frozen" / "v1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def align_hourly_grid(
    df: pd.DataFrame,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Căn chỉnh DataFrame lên lưới thời gian đều đặn từng 1 giờ (freq='1h')."""
    if df.empty:
        return df

    work = df.copy()
    if not isinstance(work.index, pd.DatetimeIndex):
        if "observed_at" in work.columns:
            work["observed_at"] = pd.to_datetime(work["observed_at"])
            work = work.set_index("observed_at")
        else:
            work.index = pd.to_datetime(work.index)

    if work.index.tz is not None:
        work.index = work.index.tz_localize(None)
    work = work[~work.index.duplicated(keep="first")].sort_index()

    start_ts = pd.Timestamp(start_date) if start_date else work.index.min()
    end_ts = pd.Timestamp(f"{end_date} 23:00:00") if end_date else work.index.max()
    full_grid = pd.date_range(start=start_ts, end=end_ts, freq="1h")
    aligned = work.reindex(full_grid)
    aligned.index.name = "observed_at"
    return aligned


def aggregate_hourly_to_daily(
    hourly_df: pd.DataFrame,
    pm25_col: str = "pm2_5",
    min_valid_hours: int = 18,
) -> pd.DataFrame:
    """Tổng hợp chuỗi 1h sang 1D theo chuẩn EPA (>= 18/24h hợp lệ)."""
    if hourly_df.empty:
        return pd.DataFrame()

    work = hourly_df.copy()
    if not isinstance(work.index, pd.DatetimeIndex):
        work.index = pd.to_datetime(work.index)
    work["obs_date"] = work.index.normalize()

    grouped = work.groupby("obs_date")
    valid_hours = grouped[pm25_col].count() if pm25_col in work.columns else pd.Series(0, index=grouped.size().index)

    daily = pd.DataFrame(index=valid_hours.index)
    daily.index.name = "observed_date"
    daily["valid_hours_count"] = valid_hours.astype(int)

    if pm25_col in work.columns:
        pm_mean = grouped[pm25_col].mean()
        pm_max = grouped[pm25_col].max()
        mask_invalid = valid_hours < min_valid_hours
        daily["pm2_5_mean"] = pm_mean.mask(mask_invalid, np.nan)
        daily["pm2_5_max"] = pm_max.mask(mask_invalid, np.nan)

    agg_map = {
        "temperature_2m": [("temperature_mean", "mean"), ("temperature_max", "max"), ("temperature_min", "min")],
        "relative_humidity_2m": [("humidity_mean", "mean")],
        "surface_pressure": [("pressure_mean", "mean")],
        "precipitation": [("precipitation_sum", "sum")],
        "wind_speed_10m": [("wind_speed_mean", "mean")],
        "boundary_layer_height": [("blh_min", "min"), ("blh_mean", "mean")],
    }
    for src_col, specs in agg_map.items():
        if src_col in work.columns:
            for out_col, func_name in specs:
                daily[out_col] = getattr(grouped[src_col], func_name)()

    return daily.sort_index()


def verify_frozen_manifest(frozen_dir: Path | None = None) -> dict:
    """Kiểm tra tính toàn vẹn SHA256 của bộ dữ liệu đóng băng Track A."""
    base = frozen_dir or FROZEN_V1_DIR
    manifest_path = base / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Không tìm thấy manifest đóng băng tại {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for fname, meta in manifest["files"].items():
        fpath = base / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Thiếu tệp dữ liệu đóng băng: {fpath}")
        actual = sha256_file(fpath)
        if actual != meta["sha256"]:
            raise ValueError(
                f"Checksum SHA256 không khớp cho {fname}: expected={meta['sha256']}, actual={actual}"
            )
    return manifest


def load_frozen_track_a(
    frozen_dir: Path | None = None,
    verify_checksum: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nạp bộ dữ liệu tĩnh Track A (observations, weather_forecasts) đã đóng băng."""
    base = frozen_dir or FROZEN_V1_DIR
    if verify_checksum:
        verify_frozen_manifest(base)
    obs = pd.read_parquet(base / "hanoi_observations.parquet")
    fc = pd.read_parquet(base / "hanoi_weather_forecasts.parquet")
    return obs, fc
