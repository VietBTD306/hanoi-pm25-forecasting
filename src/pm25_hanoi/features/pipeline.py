"""Pipeline Feature Store 2 nhánh (Ngắn hạn 1h: 24h/72h & Dài hạn 1D: 7d/14d) chống Data Leakage."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pm25_hanoi.config import BaseProjectConfig, FeatureConfig
from pm25_hanoi.data.dataset import aggregate_hourly_to_daily, align_hourly_grid
from pm25_hanoi.features.engineering import TimeSeriesFeatureBuilder
from pm25_hanoi.features.imputer import CausalTimeSeriesImputer
from pm25_hanoi.features.scaler import CausalFeatureScaler

logger = logging.getLogger(__name__)


@dataclass
class SplitBundle:
    """Gói dữ liệu Ngắn hạn (1h) đã cắt theo thời gian có rào chắn Embargo H giờ."""

    train_origins: pd.DatetimeIndex
    val_origins: pd.DatetimeIndex
    test_origins: pd.DatetimeIndex

    x_tab_raw: pd.DataFrame
    x_tab_scaled: pd.DataFrame

    seq_frame_scaled: pd.DataFrame
    target_scaler_mean: float
    target_scaler_std: float

    imputed_df: pd.DataFrame
    y_targets: pd.DataFrame
    horizon: int = 24


@dataclass
class DailySplitBundle:
    """Gói dữ liệu Dài hạn (1D: Daily Mean & Daily Max) có rào chắn Embargo H ngày."""

    train_origins: pd.DatetimeIndex
    val_origins: pd.DatetimeIndex
    test_origins: pd.DatetimeIndex

    x_tab_raw: pd.DataFrame
    x_tab_scaled: pd.DataFrame

    seq_frame_scaled: pd.DataFrame
    target_mean_scaler_mean: float
    target_mean_scaler_std: float

    daily_df: pd.DataFrame
    y_mean_targets: pd.DataFrame
    y_max_targets: pd.DataFrame
    horizon_days: int = 7


class LeakFreeFeatureStore:
    """
    Trái tim của Module 1 (Dual-Resolution):
    - Chỉ fit Imputer và Scaler trên phần dữ liệu <= train_end.
    - Hỗ trợ tích hợp Known-Future Weather Forecasts mà không rò rỉ thực đo tương lai.
    - Áp đặt Boundary Horizon Embargo (t + H <= split_end) cho cả nhánh 1h (24h/72h) & 1D (7d/14d).
    """

    def __init__(self, base_cfg: BaseProjectConfig, feat_cfg: FeatureConfig) -> None:
        self.base_cfg = base_cfg
        self.feat_cfg = feat_cfg
        self.horizon = base_cfg.forecast.horizon

        all_raw_cols = list(dict.fromkeys(feat_cfg.pollutant_cols + feat_cfg.weather_cols))
        self.imputer = CausalTimeSeriesImputer(
            target_cols=all_raw_cols,
            ffill_limit_hours=int(feat_cfg.imputation.get("ffill_limit_hours", 3)),
            flag_missing_cols=["pm2_5", "boundary_layer_height"],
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
        self.daily_tabular_scaler = CausalFeatureScaler(method=scale_method)
        self.daily_sequence_scaler = CausalFeatureScaler(method=scale_method)

        self.target_mean_: float = 0.0
        self.target_std_: float = 1.0
        self.is_fitted_: bool = False

    def build_splits(
        self,
        raw_df: pd.DataFrame,
        train_end: str | pd.Timestamp | None = None,
        val_end: str | pd.Timestamp | None = None,
        sequence_lookback: int = 168,
        horizon: int | None = None,
        weather_forecasts_df: pd.DataFrame | None = None,
        future_key_horizons: list[int] | None = None,
        include_future_weather: bool = True,
    ) -> SplitBundle:
        """Xây dựng gói dữ liệu nhánh Ngắn hạn (1h) cho H=24h hoặc mở rộng H=72h."""
        h_steps = int(horizon or self.horizon)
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
        imputed_all = self.imputer.transform(
            aligned, align_grid=False, weather_forecasts_df=weather_forecasts_df
        )

        y_train_series = imputed_all.loc[imputed_all.index <= train_cutoff, self.feat_cfg.target_col]
        self.target_mean_ = float(y_train_series.mean())
        self.target_std_ = float(y_train_series.std(ddof=0)) or 1.0

        # 2. Sinh đặc trưng Tabular 2D, Sequence 3D và (tùy chọn) Known-Future Weather Forecasts
        x_tab_raw = self.builder.transform_tabular_features(imputed_all)
        if include_future_weather and weather_forecasts_df is not None and not weather_forecasts_df.empty:
            if h_steps > 24:
                logger.warning(
                    "Horizon H=%dh > 24h với Historical Weather Forecast (stitched short-lead): "
                    "cần báo cáo rõ giả định short-lead NWP hoặc chạy kèm Ablation Past-Only.",
                    h_steps,
                )
            fut_keys = future_key_horizons or (
                self.base_cfg.forecast.extended_key_horizons
                if h_steps > 24
                else self.base_cfg.forecast.key_horizons
            )
            fut_wx = self.builder.build_known_future_weather_features(
                weather_forecasts_df, imputed_all.index, key_horizons=fut_keys
            )
            x_tab_raw = pd.concat([x_tab_raw, fut_wx], axis=1)

        seq_frame_raw = self.builder.build_sequence_base_frame(imputed_all)
        # QUAN TRỌNG: Xây nhãn y từ dữ liệu GỐC (chưa impute) để không bao giờ đánh giá trên nhãn giả
        y_targets = self.builder.build_targets(aligned, horizon=h_steps)

        # 3. Xác định mốc gốc hợp lệ (đủ lookback & không NaN)
        warmup_hours = max(self.builder.max_lookback_hours, sequence_lookback - 1)
        valid_feature_mask = x_tab_raw.notna().all(axis=1)
        valid_target_mask = y_targets.notna().all(axis=1)
        min_origin_time = aligned.index[0] + pd.Timedelta(hours=warmup_hours)

        usable_origins = aligned.index[
            (aligned.index >= min_origin_time) & valid_feature_mask & valid_target_mask
        ]

        # 4. Chặn Boundary Label Leakage: t + H <= split_end
        horizon_delta = pd.Timedelta(hours=h_steps)
        train_origins = usable_origins[usable_origins + horizon_delta <= train_cutoff]
        val_origins = usable_origins[
            (usable_origins > train_cutoff) & (usable_origins + horizon_delta <= val_cutoff)
        ]
        test_origins = usable_origins[usable_origins > val_cutoff]

        if len(train_origins) == 0:
            raise ValueError("Không đủ dữ liệu Train sau khi trừ warmup_hours và horizon embargo!")

        # 5. Fit Scalers ĐỘC QUYỀN trên tập Train
        self.tabular_scaler.fit(x_tab_raw.loc[train_origins])
        self.sequence_scaler.fit(seq_frame_raw.loc[seq_frame_raw.index <= train_cutoff])

        x_tab_scaled = self.tabular_scaler.transform(x_tab_raw.loc[usable_origins])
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
            horizon=h_steps,
        )

    def build_daily_splits(
        self,
        raw_hourly_df: pd.DataFrame,
        train_end: str | pd.Timestamp | None = None,
        val_end: str | pd.Timestamp | None = None,
        lookback_days: int | None = None,
        horizon_days: int | None = None,
        weather_forecasts_df: pd.DataFrame | None = None,
    ) -> DailySplitBundle:
        """
        Xây dựng gói dữ liệu nhánh Dài hạn theo ngày (1D: Daily Mean & Daily Max)
        cho H=7 ngày (chính) hoặc H=14 ngày (mở rộng), 100% chống Data Leakage.
        """
        h_days = int(horizon_days or self.base_cfg.forecast.daily_horizon)
        lb_days = int(lookback_days or self.base_cfg.forecast.daily_lookback_days)
        min_valid_hrs = int(self.base_cfg.forecast.min_valid_hours_per_day)

        aligned = align_hourly_grid(raw_hourly_df)
        train_cutoff_ts = pd.Timestamp(train_end or self.base_cfg.splits.train_end)
        val_cutoff_ts = pd.Timestamp(val_end or self.base_cfg.splits.val_end)
        train_cutoff_day = train_cutoff_ts.normalize()
        val_cutoff_day = val_cutoff_ts.normalize()

        # Fit imputer trên dữ liệu giờ <= train_cutoff_ts để điền khí tượng nhân quả trước khi gộp ngày
        self.imputer.fit(aligned.loc[aligned.index <= train_cutoff_ts])
        imputed_hourly = self.imputer.transform(
            aligned, align_grid=False, weather_forecasts_df=weather_forecasts_df
        )

        daily_df = aggregate_hourly_to_daily(
            imputed_hourly, pm25_col=self.feat_cfg.target_col, min_valid_hours=min_valid_hrs
        )

        # Điền khuyết ngày hiếm (nếu có) bằng ffill(limit=1) + trung vị tập Train
        train_daily_only = daily_df.loc[daily_df.index <= train_cutoff_day]
        for col in daily_df.columns:
            if col == "valid_hours_count":
                continue
            med = float(train_daily_only[col].median()) if train_daily_only[col].notna().any() else 0.0
            daily_df[col] = daily_df[col].ffill(limit=1).fillna(med)

        x_tab_daily, seq_daily, y_mean_t, y_max_t = self.builder.build_daily_features_and_targets(
            daily_df, horizon_days=h_days
        )

        warmup_days = max(30, lb_days - 1)
        min_origin_day = daily_df.index[0] + pd.Timedelta(days=warmup_days)
        usable = daily_df.index[
            (daily_df.index >= min_origin_day)
            & x_tab_daily.notna().all(axis=1)
            & y_mean_t.notna().all(axis=1)
        ]

        h_delta = pd.Timedelta(days=h_days)
        train_origins = usable[usable + h_delta <= train_cutoff_day]
        val_origins = usable[
            (usable > train_cutoff_day) & (usable + h_delta <= val_cutoff_day)
        ]
        test_origins = usable[usable > val_cutoff_day]

        if len(train_origins) == 0:
            raise ValueError("Không đủ dữ liệu Train theo ngày cho nhánh Dài hạn!")

        self.daily_tabular_scaler.fit(x_tab_daily.loc[train_origins])
        self.daily_sequence_scaler.fit(seq_daily.loc[seq_daily.index <= train_cutoff_day])

        y_tr_daily = daily_df.loc[daily_df.index <= train_cutoff_day, "pm2_5_mean"]
        d_mean = float(y_tr_daily.mean())
        d_std = float(y_tr_daily.std(ddof=0)) or 1.0

        return DailySplitBundle(
            train_origins=train_origins,
            val_origins=val_origins,
            test_origins=test_origins,
            x_tab_raw=x_tab_daily.loc[usable].copy(),
            x_tab_scaled=self.daily_tabular_scaler.transform(x_tab_daily.loc[usable]),
            seq_frame_scaled=self.daily_sequence_scaler.transform(seq_daily),
            target_mean_scaler_mean=d_mean,
            target_mean_scaler_std=d_std,
            daily_df=daily_df,
            y_mean_targets=y_mean_t.loc[usable].copy(),
            y_max_targets=y_max_t.loc[usable].copy(),
            horizon_days=h_days,
        )

    @staticmethod
    def extract_3d_windows(
        seq_frame: pd.DataFrame,
        origins: pd.DatetimeIndex,
        lookback: int = 168,
    ) -> np.ndarray:
        """
        Cắt tensor 3D kích thước (len(origins), lookback, n_features) cho RNN, LSTM & Chronos.
        Tại mỗi mốc gốc t trong `origins`, cửa sổ lấy ĐÚNG [t - lookback + 1, ..., t] (không chạm t+1).
        """
        if len(origins) == 0:
            return np.empty((0, lookback, seq_frame.shape[1]), dtype=np.float32)

        values = seq_frame.to_numpy(dtype=np.float32)
        pos_end = seq_frame.index.get_indexer(origins)
        if np.any(pos_end < lookback - 1):
            raise ValueError(
                f"Có mốc origin chưa đủ {lookback} bước lịch sử phía trước để cắt cửa sổ 3D!"
            )

        offsets = np.arange(-(lookback - 1), 1, dtype=np.int64)
        window_indices = pos_end[:, None] + offsets[None, :]
        return values[window_indices]
