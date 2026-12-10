# Hanoi PM2.5 Forecasting & Online Learning System

Hệ thống dự báo nồng độ bụi mịn **PM2.5 tại Hà Nội** End-to-End (Ngắn hạn theo giờ & Dài hạn theo ngày), tích hợp pipeline thu thập dữ liệu trạm quan trắc mặt đất tự động, khung đánh giá công bằng chống Data Leakage và cơ chế **Online Learning** thích ứng **Concept Drift**.

## 4 Nhóm Mô hình So sánh Chính thức

1. **Baseline:** `Seasonal Naive` (`t-24h` / `d-7`), `Dynamic Harmonic SARIMAX` (Kalman `.extend()`).
2. **Machine Learning:** `LightGBM` & `CatBoost` (Direct Multi-Horizon + Quantile Regression `[P10, P50, P90]`).
3. **RNN & LSTM (Deep Recurrent):** `Vanilla RNN`, `LSTM` (Point & Quantile + Stratified Replay Buffer).
4. **Chronos (Nghiên cứu mở rộng):** `Chronos-2` (Zero-Shot + Native Covariates & Fine-Tuned).

## Khung Dự báo (Dual-Resolution)

- **Ngắn hạn (Short-term, `1h`):** Lookback `168h` (7 ngày) $\rightarrow$ Horizon `24h` chính, mở rộng `72h` (`t+1, t+6, t+12, t+24, t+48, t+72`).
- **Dài hạn (Long-term, `1D` Daily Mean & Max):** Lookback `60 ngày` $\rightarrow$ Horizon `7 ngày` chính, mở rộng `14 ngày` kèm dải xác suất `[P10, P50, P90]`.

## Tài liệu Chi tiết

- Bản kế hoạch kỹ thuật & giao thức Benchmark chuẩn nghiên cứu: [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md)
- Bài giảng giải phẫu Phase 1 (MySQL Time-Series & Anti-Data Leakage): [docs/phase1_study_guide.md](docs/phase1_study_guide.md)
- Notebooks EDA & Colab GPU Lab: `notebooks/01_eda_hanoi_pm25.ipynb`, `notebooks/02_colab_benchmark_and_online_training.ipynb`

## Khởi chạy nhanh (Phase 1)

```powershell
# 1. Cài đặt môi trường Python 3.12 qua uv
uv sync

# 2. Chạy bộ Unit Test chống Data Leakage
.\.venv\Scripts\pytest.exe

# 3. Khởi động Docker MySQL 8.0 (cổng 3307) & Adminer (cổng 8080)
docker compose up -d
```
