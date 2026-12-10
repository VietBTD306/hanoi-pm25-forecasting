-- ============================================================================
-- Khởi tạo Schema chuẩn cho bài toán Dự báo PM2.5 Hà Nội (Time-Series trên MySQL)
-- Múi giờ chuẩn: Asia/Ho_Chi_Minh (UTC+07:00 - Không có DST, đơn điệu tuyệt đối)
-- ============================================================================

CREATE DATABASE IF NOT EXISTS pm25_hanoi_db
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE pm25_hanoi_db;

-- 1. Bảng quan trắc thực tế theo giờ (Chất lượng không khí + Khí tượng thực đo)
CREATE TABLE IF NOT EXISTS raw_observations (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    station_id VARCHAR(64) NOT NULL,
    observed_at DATETIME NOT NULL COMMENT 'Mốc giờ quan trắc chuẩn UTC+7 (YYYY-MM-DD HH:00:00)',

    -- Các chất ô nhiễm không khí (ug/m3)
    pm2_5 DOUBLE NULL,
    pm10 DOUBLE NULL,
    no2 DOUBLE NULL,
    co DOUBLE NULL,
    o3 DOUBLE NULL,

    -- Các biến khí tượng vật lý
    temperature_2m DOUBLE NULL COMMENT 'Nhiệt độ không khí ở độ cao 2m (C)',
    relative_humidity_2m DOUBLE NULL COMMENT 'Độ ẩm tương đối (%)',
    surface_pressure DOUBLE NULL COMMENT 'Áp suất bề mặt (hPa)',
    precipitation DOUBLE NULL COMMENT 'Lượng mưa tích lũy trong giờ (mm)',
    wind_speed_10m DOUBLE NULL COMMENT 'Tốc độ gió ở 10m (km/h)',
    wind_direction_10m DOUBLE NULL COMMENT 'Hướng gió khí tượng (0-360 độ)',
    boundary_layer_height DOUBLE NULL COMMENT 'Độ cao lớp biên khí quyển BLH (m) - Chìa khóa bắt nghịch nhiệt',

    source VARCHAR(64) NOT NULL DEFAULT 'open_meteo',
    ingested_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,

    -- Composite Unique Key vừa chống trùng dòng khi Upsert, vừa tạo B-Tree Index cho truy vấn cắt lát thời gian
    CONSTRAINT uq_station_observed_at UNIQUE (station_id, observed_at),
    INDEX idx_observed_at (observed_at)
) ENGINE=InnoDB;

-- 2. Bảng dự báo thời tiết quá khứ (Chống Exogenous Weather Leakage khi dự báo 24h tới)
CREATE TABLE IF NOT EXISTS weather_forecasts (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    station_id VARCHAR(64) NOT NULL,
    target_at DATETIME NOT NULL COMMENT 'Mốc giờ tương lai được dự báo',
    forecast_temperature_2m DOUBLE NULL,
    forecast_relative_humidity_2m DOUBLE NULL,
    forecast_surface_pressure DOUBLE NULL,
    forecast_precipitation DOUBLE NULL,
    forecast_wind_speed_10m DOUBLE NULL,
    forecast_wind_direction_10m DOUBLE NULL,
    forecast_boundary_layer_height DOUBLE NULL,
    source VARCHAR(64) NOT NULL DEFAULT 'open_meteo_historical_forecast',
    ingested_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT uq_station_target_at UNIQUE (station_id, target_at),
    INDEX idx_forecast_target_at (target_at)
) ENGINE=InnoDB;

-- 3. Bảng lưu dự báo đa bước (Multi-step H=1..24) phục vụ Prequential Evaluation & Dashboard
CREATE TABLE IF NOT EXISTS model_predictions (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    station_id VARCHAR(64) NOT NULL,
    model_name VARCHAR(64) NOT NULL COMMENT 'VD: ARIMA, RNN, LSTM, GRU, LightGBM, RiverARF',
    strategy VARCHAR(32) NOT NULL COMMENT 'static | periodic | online',
    issued_at DATETIME NOT NULL COMMENT 'Thời điểm t phát lệnh dự báo',
    target_at DATETIME NOT NULL COMMENT 'Thời điểm đích t+h (h=1..24)',
    horizon_h INT NOT NULL COMMENT 'Bước dự báo h thuộc [1..24]',
    y_pred DOUBLE NOT NULL,
    y_true DOUBLE NULL COMMENT 'Chỉ được cập nhật khi thời gian thực trôi tới target_at',
    abs_error DOUBLE NULL,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT uq_pred_key UNIQUE (station_id, model_name, strategy, issued_at, horizon_h),
    INDEX idx_model_strategy_target (model_name, strategy, target_at)
) ENGINE=InnoDB;

-- 4. Bảng lưu sự kiện phát hiện Concept Drift (ADWIN / Page-Hinkley)
CREATE TABLE IF NOT EXISTS drift_events (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    station_id VARCHAR(64) NOT NULL,
    model_name VARCHAR(64) NOT NULL,
    detector_name VARCHAR(32) NOT NULL COMMENT 'ADWIN | PageHinkley',
    detected_at DATETIME NOT NULL,
    severity VARCHAR(16) NOT NULL COMMENT 'WARNING | DRIFT',
    metric_value DOUBLE NOT NULL COMMENT 'Sai số tại thời điểm kích hoạt cảnh báo',
    notes VARCHAR(255) NULL,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,

    INDEX idx_drift_detected_at (station_id, detected_at)
) ENGINE=InnoDB;

-- 5. Bảng dữ liệu quan trắc mặt đất thực tế (OpenAQ v3 / WAQI) kèm cờ kiểm định Spike-Safe QC
CREATE TABLE IF NOT EXISTS ground_observations (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    station_id VARCHAR(64) NOT NULL,
    sensor_id VARCHAR(64) NOT NULL,
    observed_at DATETIME NOT NULL COMMENT 'Mốc giờ quan trắc chuẩn UTC+7',
    ground_pm2_5 DOUBLE NULL COMMENT 'PM2.5 đo trực tiếp từ cảm biến mặt đất (ug/m3)',
    qc_flag VARCHAR(32) NOT NULL DEFAULT 'OK' COMMENT 'OK | OUT_OF_BOUNDS | FLATLINE_FREEZE | PM_RATIO_WARN',
    source VARCHAR(64) NOT NULL DEFAULT 'openaq_v3',
    ingested_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT uq_ground_station_sensor_ts UNIQUE (station_id, sensor_id, observed_at),
    INDEX idx_ground_observed_at (station_id, observed_at)
) ENGINE=InnoDB;

-- 6. Bảng tổng hợp theo ngày (1D) phục vụ nhánh Dự báo Dài hạn (7d / 14d)
CREATE TABLE IF NOT EXISTS daily_observations (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    station_id VARCHAR(64) NOT NULL,
    observed_date DATE NOT NULL COMMENT 'Ngày quan trắc chuẩn UTC+7',
    pm2_5_mean DOUBLE NULL,
    pm2_5_max DOUBLE NULL,
    valid_hours_count INT NOT NULL DEFAULT 0 COMMENT 'Số giờ hợp lệ trong ngày (chuẩn EPA/QCVN >= 18/24)',
    temperature_mean DOUBLE NULL,
    temperature_max DOUBLE NULL,
    temperature_min DOUBLE NULL,
    humidity_mean DOUBLE NULL,
    pressure_mean DOUBLE NULL,
    precipitation_sum DOUBLE NULL,
    wind_speed_mean DOUBLE NULL,
    blh_min DOUBLE NULL,
    blh_mean DOUBLE NULL,
    source VARCHAR(64) NOT NULL DEFAULT 'daily_rollup',
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,

    CONSTRAINT uq_daily_station_date UNIQUE (station_id, observed_date),
    INDEX idx_daily_date (observed_date)
) ENGINE=InnoDB;

-- 7. Bảng theo dõi Watermark của Crawler Automation (chống mất dữ liệu & tự động Backfill)
CREATE TABLE IF NOT EXISTS crawler_runs (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    job_name VARCHAR(64) NOT NULL COMMENT 'hourly_short_term_crawl | daily_long_term_rollup',
    started_at DATETIME NOT NULL,
    finished_at DATETIME NULL,
    watermark_at DATETIME NULL COMMENT 'Mốc thời gian mới nhất đã thu thập thành công',
    rows_written INT NOT NULL DEFAULT 0,
    status VARCHAR(32) NOT NULL COMMENT 'SUCCESS | PARTIAL | FAILED',
    error_message VARCHAR(500) NULL,

    INDEX idx_crawler_job_status (job_name, status, watermark_at)
) ENGINE=InnoDB;
