"""Pipeline Feature Store hợp nhất: Đảm bảo công bằng tuyệt đối cho mọi họ mô hình."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pm25_hanoi.config import BaseProjectConfig, FeatureConfig
from pm25_hanoi.features.engineering import TimeSeriesFeatureBuilder
from pm25_hanoi.features.imputer import CausalTimeSeriesImputer
from pm25_hanoi.features.scaler import CausalFeatureScaler
from pm25_hanoi.ingestion.open_meteo_client import align_hourly_grid


@dataclass
class SplitBundle:
    """Gói dữ liệu đã cắt theo thứ tự thời gian (Chronological Split) không rò rỉ."""

    # Mốc thời gian phát dự báo t dùng chung cho tất cả mô hình trong từng tập
    train_origins: pd.DatetimeIndex
    val_origins: pd.DatetimeIndex
    test_origins: pd.DatetimeIndex

    # Đặc trưng dạng bảng 2D (chưa scale cho Tree/River & đã scale cho Linear/MLP)
    x_tab_raw: pd.DataFrame
    x_tab_scaled: pd.DataFrame

    # Đặc trưng chuỗi cơ sở theo giờ (đã scale từ Train) để cắt cửa sổ 3D cho RNN/LSTM/GRU/DLinear
    seq_frame_scaled: pd.DataFrame
    target_scaler_mean: float
    target_scaler_std: float

    # Chuỗi gốc đã điền khuyết nhân quả (phục vụ Persistence, Seasonal Naive, ARIMA/SARIMAX)
    imputed_df: pd.DataFrame

    # Ma trận nhãn tương lai Y_{t+1..t+24} theo đơn vị gốc ug/m3
    y_targets: pd.DataFrame


class LeakFreeFeatureStore:
    """
    Trái tim của Module 1:
    - Chỉ fit Imputer và Scaler trên phần dữ liệu <= train_end.
    - Chặn rò rỉ nhãn biên tập (Boundary Label Leakage): Mốc phát dự báo t thuộc tập Train
      BẮT BUỘC phải có toàn bộ 24 nhãn đích (t + 24h <= train_end) nằm trọn trong tập Train!
      Nếu lấy t = 23:00 ngày 31/12/2024 đưa vào Train, nhãn t+24 sẽ chọc sang ngày 01/01/2025 (tập Val)!
    """

    def __init__(self, base_cfg: BaseProjectConfig, feat_cfg: FeatureConfig) -> None:
        self.base_cfg = base_cfg
        self.feat_cfg = feat_cfg
        self.horizon = base_cfg.forecast.horizon

        all_raw_cols = list(dict.fromkeys(feat_cfg.pollutant_cols + feat_cfg.weather_cols))
        self.imputer = CausalTimeSeriesImputer(
            target_cols=all_raw_cols,
            ffill_limit_hours=int(feat_cfg.imputation.get("ffill_limit_hours", 3)),
        )
        self.builder = TimeSeriesFeatureBuilder(
            target_col=feat_cfg.target_col,
            pollutant_cols=feat_cfg.pollutant_cols,
            weather_cols=feat_cfg.weather_cols,
            pm25_lags=feat_cfg.lags["pm2_5"],
            aux_lags=feat_cfg.lags["auxiliary_pollutants"],
            weather_lags=feat_cfg.lags["weather"],
            rolling_windows=feat_cfg.rolling["windows_hours"],
            ewm_spans=feat_cfg.rolling["ewm_spans_hours"],
            fourier_daily_order=int(feat_cfg.cyclical.get("fourier_daily_order", 3)),
            fourier_yearly_order=int(feat_cfg.cyclical.get("fourier_yearly_order", 3)),
        )
        scale_method = feat_cfg.scaling.get("method", "standard")
        self.tabular_scaler = CausalFeatureScaler(method=scale_method)
        self.sequence_scaler = CausalFeatureScaler(method=scale_method)

        self.target_mean_: float = 0.0
        self.target_std_: float = 1.0
        self.is_fitted_: bool = False

    def build_splits(
        self,
        raw_df: pd.DataFrame,
        train_end: str | pd.Timestamp | None = None,
        val_end: str | pd.Timestamp | None = None,
        sequence_lookback: int = 168,
    ) -> SplitBundle:
        """
        Thực thi quy trình chuẩn hóa nghiêm ngặt:
        1. Tách lát quá khứ `raw_df.loc[:train_cutoff]` TRƯỚC TIÊN.
        2. Fit Imputer trên `raw_df.loc[:train_cutoff]`, rồi mới transform nhân quả toàn chuỗi.
        3. Tạo đặc trưng X_t và nhãn Y_{t+1..t+24}.
        4. Áp đặt rào chắn trưởng thành nhãn (t + H <= boundary) ở ranh giới Train/Val và Val/Test!
        """
        aligned = align_hourly_grid(raw_df)
        train_cutoff = pd.Timestamp(train_end or self.base_cfg.splits.train_end)
        val_cutoff = pd.Timestamp(val_end or self.base_cfg.splits.val_end)

        if train_cutoff >= val_cutoff:
            raise ValueError("train_end phải nhỏ hơn nghiêm ngặt so với val_end.")

        # 1. Fit Imputer ĐỘC QUYỀN trên phần dữ liệu <= train_cutoff
        raw_train_only = aligned.loc[aligned.index <= train_cutoff]
        if raw_train_only.empty:
            raise ValueError("Tập Train rỗng! Hãy kiểm tra lại mốc train_end.")

        self.imputer.fit(raw_train_only)
        imputed_all = self.imputer.transform(aligned, align_grid=False)

        # Lưu thống kê chuẩn hóa biến mục tiêu PM2.5 chỉ trên Train (phục vụ giải chuẩn cho RNN/LSTM)
        y_train_series = imputed_all.loc[imputed_all.index <= train_cutoff, self.feat_cfg.target_col]
        self.target_mean_ = float(y_train_series.mean())
        self.target_std_ = float(y_train_series.std(ddof=0)) or 1.0

        # 2. Sinh đặc trưng Tabular 2D và Sequence Base 2D (nhân quả 100%)
        x_tab_raw = self.builder.transform_tabular_features(imputed_all)
        seq_frame_raw = self.builder.build_sequence_base_frame(imputed_all)
        y_targets = self.builder.build_targets(imputed_all, horizon=self.horizon)

        # 3. Xác định mốc khởi đầu hợp lệ (đủ độ trễ quá khứ cho cả Tabular lẫn Sequence)
        warmup_hours = max(self.builder.max_lookback_hours, sequence_lookback - 1)
        valid_feature_mask = x_tab_raw.notna().all(axis=1)
        valid_target_mask = y_targets.notna().all(axis=1)
        min_origin_time = aligned.index[0] + pd.Timedelta(hours=warmup_hours)

        usable_origins = aligned.index[
            (aligned.index >= min_origin_time) & valid_feature_mask & valid_target_mask
        ]

        # 4. Chặn Boundary Label Leakage:
        # Một mẫu ở gốc t cần nhãn tới t + H. Do đó mẫu cuối cùng của Train chỉ được phép có t + H <= train_cutoff!
        horizon_delta = pd.Timedelta(hours=self.horizon)
        train_origins = usable_origins[usable_origins + horizon_delta <= train_cutoff]
        val_origins = usable_origins[
            (usable_origins > train_cutoff) & (usable_origins + horizon_delta <= val_cutoff)
        ]
        test_origins = usable_origins[usable_origins > val_cutoff]

        if len(train_origins) == 0:
            raise ValueError(
                "Không đủ dữ liệu Train sau khi trừ warmup_hours và horizon embargo!"
            )

        # 5. Fit Scalers ĐỘC QUYỀN trên phần dữ liệu <= train_cutoff
        self.tabular_scaler.fit(x_tab_raw.loc[train_origins])
        self.sequence_scaler.fit(seq_frame_raw.loc[seq_frame_raw.index <= train_cutoff])

        x_tab_scaled = self.tabular_scaler.transform(x_tab_raw.loc[usable_origins])
        # Khôi phục toàn bộ bảng theo usable_origins để đồng bộ chỉ mục
        x_tab_raw_usable = x_tab_raw.loc[usable_origins].copy()
        y_targets_usable = y_targets.loc[usable_origins].copy()
        seq_frame_scaled = self.sequence_scaler.transform(seq_frame_raw)

        self.is_fitted_ = True

        return SplitBundle(
            train_origins=train_origins,
            val_origins=val_origins,
            test_origins=test_origins,
            x_tab_raw=x_tab_raw_usable,
            x_tab_scaled=x_tab_scaled,
            seq_frame_scaled=seq_frame_scaled,
            target_scaler_mean=self.target_mean_,
            target_scaler_std=self.target_std_,
            imputed_df=imputed_all,
            y_targets=y_targets_usable,
        )

    @staticmethod
    def extract_3d_windows(
        seq_frame: pd.DataFrame,
        origins: pd.DatetimeIndex,
        lookback: int = 168,
    ) -> np.ndarray:
        """
        Cắt tensor 3D kích thước (len(origins), lookback, n_features) cho RNN/LSTM/GRU/TCN/DLinear.
        Tại mỗi mốc gốc t trong `origins`, cửa sổ lấy ĐÚNG [t - lookback + 1h, ..., t] (không chạm t+1).
        """
        if len(origins) == 0:
            return np.empty((0, lookback, seq_frame.shape[1]), dtype=np.float32)

        values = seq_frame.to_numpy(dtype=np.float32)
        pos_End = seq_frame.index.get_indexer(origins)
        if np.any(pos_End < lookback - 1):
            raise ValueError(
                f"Có mốc origin chưa đủ {lookback} giờ lịch sử phía trước để cắt cửa sổ 3D!"
            )

        # Tạo ma trận chỉ số vector hóa nhanh gấp ~50 lần vòng lặp Python
        offsets = np.arange(-(lookback - 1), 1, dtype=np.int64)  # [-L+1, ..., 0]
        window_indices = pos_End[:, None] + offsets[None, :]
        return values[window_indices]
