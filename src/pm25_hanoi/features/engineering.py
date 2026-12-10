"""Trích xuất đặc trưng chuỗi thời gian nhân quả (Lags, Rolling, EWMA, Wind u/v, Fourier)."""

from __future__ import annotations

import numpy as np
import pandas as pd


class TimeSeriesFeatureBuilder:
    """
    Biến đổi chuỗi quan trắc đã điền khuyết thành ma trận đặc trưng X_t (100% nhân quả <= t)
    và ma trận nhãn đa bước Y_{t+1..t+24} tách biệt hoàn toàn.
    """

    def __init__(
        self,
        target_col: str = "pm2_5",
        pollutant_cols: list[str] | None = None,
        weather_cols: list[str] | None = None,
        pm25_lags: list[int] | None = None,
        aux_lags: list[int] | None = None,
        weather_lags: list[int] | None = None,
        rolling_windows: list[int] | None = None,
        ewm_spans: list[int] | None = None,
        fourier_daily_order: int = 3,
        fourier_yearly_order: int = 3,
    ) -> None:
        self.target_col = target_col
        self.pollutant_cols = pollutant_cols or ["pm2_5", "pm10", "no2", "co", "o3"]
        self.weather_cols = weather_cols or [
            "temperature_2m",
            "relative_humidity_2m",
            "surface_pressure",
            "precipitation",
            "wind_speed_10m",
            "wind_direction_10m",
            "boundary_layer_height",
        ]
        self.pm25_lags = sorted(pm25_lags or [0, 1, 2, 3, 6, 12, 24, 48, 72, 168])
        self.aux_lags = sorted(aux_lags or [0, 1, 6, 24])
        self.weather_lags = sorted(weather_lags or [0, 1, 6, 24])
        self.rolling_windows = sorted(rolling_windows or [6, 12, 24, 72, 168])
        self.ewm_spans = sorted(ewm_spans or [6, 24])
        self.fourier_daily_order = fourier_daily_order
        self.fourier_yearly_order = fourier_yearly_order

        if any(k < 0 for k in self.pm25_lags + self.aux_lags + self.weather_lags):
            raise ValueError("Mọi khoảng trễ (lag) bắt buộc phải >= 0 để chống nhìn trộm tương lai!")

    @property
    def max_lookback_hours(self) -> int:
        """Số giờ lịch sử tối thiểu cần có để mọi lag và rolling đều đủ cửa sổ."""
        candidates = (
            self.pm25_lags
            + self.aux_lags
            + self.weather_lags
            + self.rolling_windows
            + self.ewm_spans
        )
        return max(candidates) if candidates else 0

    @staticmethod
    def compute_wind_vectors(
        wind_speed: pd.Series, wind_dir_deg: pd.Series
    ) -> tuple[pd.Series, pd.Series]:
        """
        Phân rã tốc độ & hướng gió khí tượng (0° = 360° = gió Bắc) thành 2 trục trực giao:
        - wind_u: Thành phần Tây -> Đông
        - wind_v: Thành phần Nam -> Bắc (âm mạnh = Gió mùa Đông Bắc tràn về Hà Nội)
        """
        rad = np.deg2rad(wind_dir_deg.astype("float64"))
        spd = wind_speed.astype("float64")
        u = -spd * np.sin(rad)
        v = -spd * np.cos(rad)
        return u, v

    @staticmethod
    def build_calendar_features(
        index: pd.DatetimeIndex,
        fourier_daily_order: int = 3,
        fourier_yearly_order: int = 3,
    ) -> pd.DataFrame:
        """
        Sinh đặc trưng chu kỳ thời gian tất định (Deterministic Calendar & Fourier Harmonics).
        Đặc trưng này hợp lệ cả ở hiện tại t lẫn tương lai t+h (phục vụ SARIMAX & Multi-step).
        """
        cal: dict[str, np.ndarray] = {}
        hour = index.hour.to_numpy(dtype="float64")
        dow = index.day_of_week.to_numpy(dtype="float64")
        # Quy đổi ngày trong năm có tính đến giờ trong ngày để đường cong mượt liên tục
        doy = index.day_of_year.to_numpy(dtype="float64") + hour / 24.0

        cal["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        cal["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
        cal["is_weekend"] = (dow >= 5.0).astype("float64")

        for k in range(1, fourier_daily_order + 1):
            angle_d = 2.0 * np.pi * k * hour / 24.0
            cal[f"fourier_day_sin_{k}"] = np.sin(angle_d)
            cal[f"fourier_day_cos_{k}"] = np.cos(angle_d)

        for k in range(1, fourier_yearly_order + 1):
            angle_y = 2.0 * np.pi * k * doy / 365.25
            cal[f"fourier_year_sin_{k}"] = np.sin(angle_y)
            cal[f"fourier_year_cos_{k}"] = np.cos(angle_y)

        return pd.DataFrame(cal, index=index)

    def build_sequence_base_frame(self, df_imputed: pd.DataFrame) -> pd.DataFrame:
        """
        Tạo bảng đặc trưng cơ sở theo từng mốc giờ (không nhân bản quá nhiều cột lag rời rạc)
        dành riêng cho các mô hình chuỗi 3D (RNN, LSTM, GRU, TCN, DLinear) tự học cửa sổ [t-L+1 : t].
        """
        seq_cols: dict[str, pd.Series] = {}

        for col in self.pollutant_cols:
            if col in df_imputed.columns:
                seq_cols[col] = df_imputed[col].astype("float64")

        # Biến vật lý khí tượng (bỏ wind_direction_10m thô vì bị đứt gãy ở 0/360 độ, thay bằng u, v)
        for col in self.weather_cols:
            if col == "wind_direction_10m":
                continue
            if col in df_imputed.columns:
                seq_cols[col] = df_imputed[col].astype("float64")

        if {"wind_speed_10m", "wind_direction_10m"}.issubset(df_imputed.columns):
            u, v = self.compute_wind_vectors(
                df_imputed["wind_speed_10m"], df_imputed["wind_direction_10m"]
            )
            seq_cols["wind_u"] = u
            seq_cols["wind_v"] = v

        if {"wind_speed_10m", "boundary_layer_height"}.issubset(df_imputed.columns):
            # Hệ số thông gió khí quyển: khi gió lặng + nghịch nhiệt BLH thấp -> bụi bị nhốt sát mặt đất
            seq_cols["ventilation_coef"] = (
                df_imputed["wind_speed_10m"] * df_imputed["boundary_layer_height"]
            )

        if "pm2_5_is_missing" in df_imputed.columns:
            seq_cols["pm2_5_is_missing"] = df_imputed["pm2_5_is_missing"].astype("float64")

        base_df = pd.DataFrame(seq_cols, index=df_imputed.index)
        cal_df = self.build_calendar_features(
            df_imputed.index,
            fourier_daily_order=self.fourier_daily_order,
            fourier_yearly_order=self.fourier_yearly_order,
        )
        return pd.concat([base_df, cal_df], axis=1)

    def transform_tabular_features(self, df_imputed: pd.DataFrame) -> pd.DataFrame:
        """
        Tạo bảng đặc trưng Tabular X_t phục vụ LightGBM, XGBoost, River và SARIMAX exogenous.
        Mọi phép tính tại dòng t CHỈ truy cập dữ liệu ở chỉ số <= t.
        """
        feats: dict[str, pd.Series] = {}
        y = df_imputed[self.target_col].astype("float64")

        # 1. Đặc trưng trễ (Lags) của PM2.5
        for lag in self.pm25_lags:
            feats[f"{self.target_col}_lag_{lag}"] = y.shift(lag)

        # 2. Đặc trưng động lượng / tốc độ biến thiên nhân quả (Causal Momentum)
        feats[f"{self.target_col}_diff_1h"] = y - y.shift(1)
        feats[f"{self.target_col}_diff_6h"] = y - y.shift(6)
        feats[f"{self.target_col}_diff_24h"] = y - y.shift(24)

        # 3. Cửa sổ trượt nhân quả [t - W + 1, t] (center=False mặc định của Pandas)
        for w in self.rolling_windows:
            roll = y.rolling(window=w, min_periods=1, center=False)
            feats[f"{self.target_col}_roll_mean_{w}h"] = roll.mean()
            feats[f"{self.target_col}_roll_std_{w}h"] = roll.std(ddof=0)
            feats[f"{self.target_col}_roll_max_{w}h"] = roll.max()
            feats[f"{self.target_col}_roll_min_{w}h"] = roll.min()

        # 4. Trung bình trượt hàm mũ đệ quy (EWMA: m_t = alpha * y_t + (1 - alpha) * m_{t-1})
        for span in self.ewm_spans:
            feats[f"{self.target_col}_ewm_mean_{span}h"] = y.ewm(span=span, adjust=False).mean()

        # 5. Khí ô nhiễm phụ trợ (PM10, NO2, CO, O3)
        for col in self.pollutant_cols:
            if col == self.target_col or col not in df_imputed.columns:
                continue
            s = df_imputed[col].astype("float64")
            for lag in self.aux_lags:
                feats[f"{col}_lag_{lag}"] = s.shift(lag)

        # 6. Biến khí tượng vật lý + Vector gió (u, v) + Chỉ số nghịch nhiệt BLH
        work_wx = df_imputed.copy()
        wx_feature_names: list[str] = [
            c for c in self.weather_cols if c != "wind_direction_10m" and c in work_wx.columns
        ]
        if {"wind_speed_10m", "wind_direction_10m"}.issubset(work_wx.columns):
            u, v = self.compute_wind_vectors(
                work_wx["wind_speed_10m"], work_wx["wind_direction_10m"]
            )
            work_wx["wind_u"] = u
            work_wx["wind_v"] = v
            wx_feature_names.extend(["wind_u", "wind_v"])

        if {"wind_speed_10m", "boundary_layer_height"}.issubset(work_wx.columns):
            work_wx["ventilation_coef"] = (
                work_wx["wind_speed_10m"] * work_wx["boundary_layer_height"]
            )
            wx_feature_names.append("ventilation_coef")

        for col in wx_feature_names:
            s = work_wx[col].astype("float64")
            for lag in self.weather_lags:
                feats[f"{col}_lag_{lag}"] = s.shift(lag)

        if "boundary_layer_height" in work_wx.columns:
            blh = work_wx["boundary_layer_height"].astype("float64")
            feats["blh_diff_6h"] = blh - blh.shift(6)
            feats["blh_roll_mean_24h"] = blh.rolling(window=24, min_periods=1, center=False).mean()

        if "precipitation" in work_wx.columns:
            rain = work_wx["precipitation"].astype("float64")
            # Tổng mưa tích lũy 6h và 24h vừa qua phản ánh hiệu ứng rửa trôi ướt (wet scavenging)
            feats["precip_sum_6h"] = rain.rolling(window=6, min_periods=1, center=False).sum()
            feats["precip_sum_24h"] = rain.rolling(window=24, min_periods=1, center=False).sum()

        # 7. Cờ dữ liệu khuyết
        for flag_col in ("pm2_5_is_missing", "raw_missing_count"):
            if flag_col in df_imputed.columns:
                feats[flag_col] = df_imputed[flag_col].astype("float64")

        tabular_df = pd.DataFrame(feats, index=df_imputed.index)
        cal_df = self.build_calendar_features(
            df_imputed.index,
            fourier_daily_order=self.fourier_daily_order,
            fourier_yearly_order=self.fourier_yearly_order,
        )
        return pd.concat([tabular_df, cal_df], axis=1)

    def build_targets(self, df_raw_or_imputed: pd.DataFrame, horizon: int = 24) -> pd.DataFrame:
        """
        Tạo ma trận nhãn tương lai Y = [target_t+1, ..., target_t+24].
        LƯU Ý: Hàm này TÁCH BIỆT hoàn toàn khỏi transform_tabular_features() để X_t
        không bao giờ vô tình chạm vào các giá trị tương lai.
        """
        y = df_raw_or_imputed[self.target_col].astype("float64")
        targets = {f"target_t+{h}": y.shift(-h) for h in range(1, horizon + 1)}
        target_df = pd.DataFrame(targets, index=df_raw_or_imputed.index)
        return target_df
