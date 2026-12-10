"""Bộ điền khuyết nhân quả (Causal Imputer) cho dữ liệu chuỗi thời gian."""

from __future__ import annotations

import pandas as pd

from pm25_hanoi.ingestion.open_meteo_client import align_hourly_grid


class CausalTimeSeriesImputer:
    """
    Xử lý Missing Values tuyệt đối KHÔNG nhìn vào tương lai:
    1. Căn chỉnh lưới 1 giờ liên tục để không bỏ sót khoảng trống ẩn.
    2. Ghi nhận cột cờ thiếu dữ liệu (pm2_5_is_missing, raw_missing_count) trước khi điền.
    3. Forward-fill tối đa `ffill_limit_hours` (mặc định 3h) từ các giờ ngay trước đó.
    4. Với khoảng trống > 3h: Tra cứu bảng trung vị (month, hour) -> (hour) -> global
       được học ĐỘC QUYỀN trên tập Train quá khứ (frozen lookup).
    """

    def __init__(self, target_cols: list[str], ffill_limit_hours: int = 3) -> None:
        self.target_cols = list(target_cols)
        self.ffill_limit_hours = ffill_limit_hours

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

    def transform(self, df: pd.DataFrame, align_grid: bool = True) -> pd.DataFrame:
        """Điền khuyết nhân quả: thay đổi dữ liệu > t không làm suy suyển kết quả tại <= t."""
        if not self.is_fitted_:
            raise RuntimeError("Phải gọi CausalTimeSeriesImputer.fit(df_train) trước khi transform().")

        work = align_hourly_grid(df) if align_grid else df.copy()
        present_cols = [c for c in self.target_cols if c in work.columns]

        # Lưu dấu vết dữ liệu khuyết trước khi điền (rất hữu ích cho mô hình nhận diện sự cố cảm biến)
        if "pm2_5" in work.columns:
            work["pm2_5_is_missing"] = work["pm2_5"].isna().astype("float64")
        work["raw_missing_count"] = work[present_cols].isna().sum(axis=1).astype("float64")

        idx_month = work.index.month
        idx_hour = work.index.hour
        multi_keys = pd.MultiIndex.from_arrays([idx_month, idx_hour])

        for col in present_cols:
            s = pd.to_numeric(work[col], errors="coerce")

            # Bước 1: Chỉ điền tiến từ quá khứ gần (t-1 .. t-ffill_limit), TUYỆT ĐỐI KHÔNG bfill()
            if self.ffill_limit_hours > 0:
                s = s.ffill(limit=self.ffill_limit_hours)

            # Bước 2: Nếu vẫn còn NaN (mất điện/mất kết nối > 3h hoặc đầu chuỗi), dùng bảng trung vị Train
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
