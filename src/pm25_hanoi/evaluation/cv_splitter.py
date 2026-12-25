"""Chiến lược chia tập 4-Fold Seasonal Expanding-Window CV + Strict Temporal Hold-out."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TemporalFold:
    """Một fold mở rộng theo thời gian có rào chắn Embargo H giờ."""

    name: str
    season_label: str
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    embargo_hours: int


DEFAULT_SEASONAL_FOLDS: list[tuple[str, str, str, str]] = [
    # (fold_name, season_label, train_end, val_end)
    # 4 mùa liên tiếp của chu kỳ 2024-11 -> 2025-10 (trước Hold-out 12 tháng 2025-11 -> 2026-10)
    ("fold_1_winter", "Winter (NDJ)", "2024-10-31 23:00:00", "2025-01-31 23:00:00"),
    ("fold_2_spring", "Spring (FMA)", "2025-01-31 23:00:00", "2025-04-30 23:00:00"),
    ("fold_3_summer", "Summer (MJJ)", "2025-04-30 23:00:00", "2025-07-31 23:00:00"),
    ("fold_4_autumn", "Autumn (ASO)", "2025-07-31 23:00:00", "2025-10-31 23:00:00"),
]


class SeasonalExpandingCVSplitter:
    """
    Bộ chia tập Expanding-Window theo 4 mùa Hà Nội với Boundary Embargo = H giờ:
    - Mọi origin t trong Train thỏa mãn: t + H <= train_end.
    - Mọi origin t trong Val thỏa mãn: t > train_end + H (Embargo) và t + H <= val_end.
    - Đảm bảo 0% giao thoa nhãn giữa Train và Val ở mọi fold.
    """

    def __init__(
        self,
        horizon_hours: int = 24,
        folds_spec: list[tuple[str, str, str, str]] | None = None,
        holdout_val_end: str = "2025-10-31 23:00:00",
    ) -> None:
        self.horizon_hours = int(horizon_hours)
        self.folds_spec = folds_spec or DEFAULT_SEASONAL_FOLDS
        self.holdout_val_end = pd.Timestamp(holdout_val_end)

    def get_folds(self) -> list[TemporalFold]:
        embargo = pd.Timedelta(hours=self.horizon_hours)
        folds: list[TemporalFold] = []
        for name, season, tr_end_str, va_end_str in self.folds_spec:
            tr_end = pd.Timestamp(tr_end_str)
            va_end = pd.Timestamp(va_end_str)
            va_start = tr_end + embargo + pd.Timedelta(hours=1)
            if va_start >= va_end:
                raise ValueError(f"Fold {name} không hợp lệ: val_start ({va_start}) >= val_end ({va_end})")
            folds.append(
                TemporalFold(
                    name=name,
                    season_label=season,
                    train_end=tr_end,
                    val_start=va_start,
                    val_end=va_end,
                    embargo_hours=self.horizon_hours,
                )
            )
        return folds

    def split_origins(
        self,
        usable_origins: pd.DatetimeIndex,
        fold: TemporalFold,
    ) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
        """Cắt danh sách mốc gốc (origins) cho 1 fold, bảo toàn Embargo = H giờ."""
        h_delta = pd.Timedelta(hours=self.horizon_hours)
        train_origins = usable_origins[usable_origins + h_delta <= fold.train_end]
        val_origins = usable_origins[
            (usable_origins >= fold.val_start) & (usable_origins + h_delta <= fold.val_end)
        ]
        return train_origins, val_origins

    def split_holdout_origins(
        self,
        usable_origins: pd.DatetimeIndex,
    ) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
        """Cắt tập Train+Val (<= 2025-10-31) và Final 12-Month Hold-out Test (2025-11 -> 2026-10)."""
        h_delta = pd.Timedelta(hours=self.horizon_hours)
        dev_origins = usable_origins[usable_origins + h_delta <= self.holdout_val_end]
        test_start = self.holdout_val_end + h_delta + pd.Timedelta(hours=1)
        test_origins = usable_origins[usable_origins >= test_start]
        return dev_origins, test_origins
