"""Bộ điền khuyết nhân quả phân tầng theo độ dài khoảng trống (Gap-Length Aware Causal Imputer)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pm25_hanoi.ingestion.open_meteo_client import align_hourly_grid


class CausalTimeSeriesImputer:
    """
    Xử lý Missing Values theo độ dài khoảng trống và TUYỆT ĐỐI KHÔNG nhìn vào tương lai:
    1. Căn chỉnh lưới 1 giờ liên tục để không bỏ sót khoảng trống ẩn.
    2. Ghi nhận cờ nhị phân `<col>_is_missing` cho các cột quan trọng (mặc định `pm2_5` và
       `boundary_layer_height` — khắc phục triệt để 13% BLH bị khuyết) TRƯỚC khi điền.
    3. Gap ngắn (<= 3h): Forward-fill nhân quả (`ffill(limit=3)`).
    4. Gap trung bình (4h - 24h): Trung vị cùng khung giờ trong 14 ngày QUÁ KHỨ gần nhất
       (`shift(24*k)` với k=1..14, chỉ nhìn ngược về quá khứ).
    5. Gap dài (> 24h): Tra cứu bảng trung vị `(month, hour) -> (hour) -> global`
       học ĐỘC QUYỀN trên tập Train quá khứ (frozen lookup).
    """

    def __init__(
        self,
        target_cols: list[str],
        ffill_limit_hours: int = 3,
        flag_missing_cols: list[str] | None = None,
        rolling_past_days: int = 14,
    ) -> None:
        self.target_cols = list(target_cols)
        self.ffill_limit_hours = ffill_limit_hours
        self.flag_missing_cols = list(
            flag_missing_cols or ["pm2_5", "boundary_layer_height"]
        )
        self.rolling_past_days = rolling_past_days

        self.month_hour_medians_: dict[str, pd.Series] = {}
        self.hour_medians_: dict[str, pd.Series] = {}
        self.global_medians_: dict[str, float] = {}
        self.is_fitted_: bool = False

    def fit(self, df_train: pd.DataFrame) -> CausalTimeSeriesImputer:
        """Chỉ học thống kê điền khuyết từ tập Train quá khứ."""
        aligned = align_hourly_grid(df_train)
        months = aligned.index.month
        hours = aligned.index.hour

        for col in self.target_cols:
            if col not in aligned.columns:
                continue
            s = pd.to_numeric(aligned[col], errors="coerce")
            global_med = float(s.median()) if s.notna().any() else 0.0
            self.global_medians_[col] = global_med
            self.hour_medians_[col] = s.groupby(hours).median().fillna(global_med)
            self.month_hour_medians_[col] = s.groupby([months, hours]).median().fillna(global_med)

        self.is_fitted_ = True
        return self

    def _causal_past_same_hour_median(self, s: pd.Series) -> pd.Series:
        """
        Tính trung vị cùng khung giờ trong `rolling_past_days` ngày quá khứ gần nhất (t-24, t-48, ...).
        100% nhân quả: không chạm vào bất kỳ giá trị nào ở > t.
        """
        if self.rolling_past_days <= 0:
            return pd.Series(np.nan, index=s.index, dtype="float64")
        lag_cols = [s.shift(24 * k) for k in range(1, self.rolling_past_days + 1)]
        lag_mat = pd.concat(lag_cols, axis=1).to_numpy(dtype="float64")
        med = np.full(len(s), np.nan, dtype="float64")
        has_valid = np.isfinite(lag_mat).any(axis=1)
        if np.any(has_valid):
            med[has_valid] = np.nanmedian(lag_mat[has_valid], axis=1)
        return pd.Series(med, index=s.index, dtype="float64")

    def transform(
        self,
        df: pd.DataFrame,
        align_grid: bool = True,
        weather_forecasts_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Điền khuyết nhân quả: thay đổi dữ liệu > t không làm đổi bất kỳ bit nào tại <= t."""
        if not self.is_fitted_:
            raise RuntimeError("Phải gọi CausalTimeSeriesImputer.fit(df_train) trước khi transform().")

        work = align_hourly_grid(df) if align_grid else df.copy()
        present_cols = [c for c in self.target_cols if c in work.columns]

        # 1. Lưu cờ thiếu dữ liệu gốc (đặc biệt cho pm2_5 và boundary_layer_height) TRƯỚC khi điền
        for fcol in self.flag_missing_cols:
            if fcol in work.columns:
                work[f"{fcol}_is_missing"] = work[fcol].isna().astype("float64")
        work["raw_missing_count"] = work[present_cols].isna().sum(axis=1).astype("float64")

        # 2. Dự phòng vật lý cho boundary_layer_height từ dự báo NWP tại đúng mốc t (nếu ERA5 khuyết)
        if (
            weather_forecasts_df is not None
            and "boundary_layer_height" in work.columns
            and "forecast_boundary_layer_height" in weather_forecasts_df.columns
        ):
            fc_blh = pd.to_numeric(
                weather_forecasts_df["forecast_boundary_layer_height"].reindex(work.index),
                errors="coerce",
            )
            work["boundary_layer_height"] = pd.to_numeric(
                work["boundary_layer_height"], errors="coerce"
            ).fillna(fc_blh)

        idx_month = work.index.month
        idx_hour = work.index.hour
        multi_keys = pd.MultiIndex.from_arrays([idx_month, idx_hour])

        for col in present_cols:
            raw_s = pd.to_numeric(work[col], errors="coerce")
            s = raw_s.copy()

            # Bước A — Gap ngắn (<= 3h): Forward-fill nhân quả
            if self.ffill_limit_hours > 0:
                s = s.ffill(limit=self.ffill_limit_hours)

            # Bước B — Gap trung bình (4h - 24h): Trung vị cùng khung giờ 14 ngày quá khứ gần nhất
            if s.isna().any():
                past_hr_med = self._causal_past_same_hour_median(raw_s)
                s = s.fillna(past_hr_med)

            # Bước C — Gap dài (> 24h hoặc đầu chuỗi): Bảng trung vị Train đóng băng
            if s.isna().any():
                mh_fill = pd.Series(
                    self.month_hour_medians_[col].reindex(multi_keys).to_numpy(),
                    index=work.index,
                    dtype="float64",
                )
                h_fill = pd.Series(
                    self.hour_medians_[col].reindex(idx_hour).to_numpy(),
                    index=work.index,
                    dtype="float64",
                )
                s = s.fillna(mh_fill).fillna(h_fill).fillna(self.global_medians_[col])

            work[col] = s.astype("float64")

        return work
