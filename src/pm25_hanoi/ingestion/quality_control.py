"""Bộ kiểm soát chất lượng cảm biến Spike-Safe QC (lọc lỗi vật lý, KHÔNG cắt đỉnh ô nhiễm thật)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class QCReport:
    total_rows: int
    out_of_bounds_count: int
    flatline_count: int
    pm_ratio_violation_count: int


class SpikeSafeQualityController:
    """
    Kiểm định chất lượng cảm biến mặt đất theo nguyên tắc vật lý khí quyển:
    1. Chặn biên vật lý bất khả thi: pm2_5 < 0 hoặc pm2_5 > 1000 ug/m3 -> gán NaN + ghi cờ.
    2. Phát hiện cảm biến treo cứng (Flatline Freeze): giá trị giống hệt nhau > 12h liên tiếp -> gán NaN.
    3. Kiểm tra nhất quán PM2.5 vs PM10: đánh cờ khi PM2.5 > 1.15 * PM10 (nhưng giữ nguyên nếu thiếu PM10).
    4. TUYỆT ĐỐI KHÔNG dùng IQR hoặc Z-score để xóa/clip các đợt nghịch nhiệt cực đoan (150–350 ug/m3)!
    """

    def __init__(
        self,
        pm25_min: float = 0.0,
        pm25_max: float = 1000.0,
        pm25_to_pm10_max_ratio: float = 1.15,
        flatline_max_consecutive_hours: int = 12,
    ) -> None:
        self.pm25_min = pm25_min
        self.pm25_max = pm25_max
        self.pm25_to_pm10_max_ratio = pm25_to_pm10_max_ratio
        self.flatline_max_consecutive_hours = flatline_max_consecutive_hours

    def detect_flatline_mask(self, series: pd.Series) -> pd.Series:
        """Trả về mask True tại các chuỗi giá trị lặp y hệt nhau quá ngưỡng giờ liên tiếp."""
        s = pd.to_numeric(series, errors="coerce")
        valid = s.notna()
        # Tạo mã nhóm mới mỗi khi giá trị thay đổi hoặc gặp NaN
        change_group = (s.ne(s.shift(1)) | ~valid).cumsum()
        run_lengths = s.groupby(change_group).transform("count")
        return valid & (run_lengths > self.flatline_max_consecutive_hours)

    def apply(
        self,
        df: pd.DataFrame,
        pm25_col: str = "pm2_5",
        pm10_col: str = "pm10",
    ) -> tuple[pd.DataFrame, QCReport]:
        """Áp dụng Spike-Safe QC nhân quả, trả về DataFrame sạch kèm cột cờ `qc_flag` và báo cáo."""
        out = df.copy()
        if pm25_col not in out.columns:
            return out, QCReport(len(out), 0, 0, 0)

        s = pd.to_numeric(out[pm25_col], errors="coerce")
        qc_flags = pd.Series("OK", index=out.index, dtype="object")

        # 1. Biên vật lý bất khả thi
        oob_mask = s.notna() & ((s < self.pm25_min) | (s > self.pm25_max))
        qc_flags.loc[oob_mask] = "OUT_OF_BOUNDS"
        s.loc[oob_mask] = np.nan

        # 2. Cảm biến treo cứng (Flatline freeze)
        flat_mask = self.detect_flatline_mask(s)
        qc_flags.loc[flat_mask] = "FLATLINE_FREEZE"
        s.loc[flat_mask] = np.nan

        # 3. Kiểm tra nhất quán PM2.5 <= 1.15 * PM10 (chỉ ghi cờ cảnh báo, không tự xóa PM2.5 nếu PM10 lỗi)
        ratio_count = 0
        if pm10_col in out.columns:
            pm10 = pd.to_numeric(out[pm10_col], errors="coerce")
            ratio_mask = s.notna() & pm10.notna() & (pm10 > 0) & (s > pm10 * self.pm25_to_pm10_max_ratio)
            ratio_count = int(ratio_mask.sum())
            qc_flags.loc[ratio_mask & (qc_flags == "OK")] = "PM_RATIO_WARN"

        out[pm25_col] = s
        out["qc_flag"] = qc_flags

        report = QCReport(
            total_rows=len(out),
            out_of_bounds_count=int(oob_mask.sum()),
            flatline_count=int(flat_mask.sum()),
            pm_ratio_violation_count=ratio_count,
        )
        return out, report
