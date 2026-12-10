# Kế hoạch Dự án & Giao thức Benchmark (v2.1 — Finalized)
## Hệ thống Dự báo Bụi mịn PM2.5 Hà Nội (Ngắn hạn & Dài hạn + Online Learning)

---

## 1. Dữ liệu Quan trắc Mặt đất & Crawler Automation

### 1.1. Kiến trúc Dữ liệu 2 Lớp
- **Target thực tế ($y_t$ — Ground-level Monitoring):** Thu thập từ **OpenAQ API v3** (`/v3/locations?iso=VN` $\rightarrow$ `/v3/sensors/{sensor_id}/hours`, xác thực qua `X-API-Key`) tại các trạm mặt đất Hà Nội (mạng lưới quan trắc Hà Nội / ĐSQ Mỹ) + nguồn dự phòng **WAQI API**.
- **Past-Observed Covariates ($Z_{\le t}$):** Khí tượng thực đo ERA5 (`temperature_2m`, `relative_humidity_2m`, `surface_pressure`, `precipitation`, `wind_u`, `wind_v`, `boundary_layer_height` kèm cờ `<col>_is_missing`) + nền khu vực Open-Meteo CAMS (`cams_pm2_5`, `pm10`, `no2`, `co`, `o3`).
- **Known-Future Covariates ($U_{t+1:t+H}$):** Dự báo thời tiết NWP tương lai từ Open-Meteo Forecast API (1–16 ngày) + sóng hài Fourier ngày/năm + ngày lễ Việt Nam.
- **Spike-Safe Sensor QC:** Chỉ lọc lỗi vật lý bất khả thi (`pm2_5 < 0`, `pm2_5 > 1000 µg/m³`, `flatline > 12h` với $\sigma = 0$); tuyệt đối không dùng IQR/Z-score cắt bỏ các đợt đỉnh nghịch nhiệt thực tế.

### 1.2. Crawler Automation Đồng bộ Mốc Dự đoán (`APScheduler` + MySQL Watermark)
- **Chu kỳ Ngắn hạn (`05 * * * *` — phút 05 mỗi giờ):** Crawl OpenAQ v3 + Open-Meteo giờ $t$ & forecast 72h $\rightarrow$ Spike-Safe QC + Upsert MySQL $\rightarrow$ `DelayedMaturationQueue` + `ADWIN` Drift Check / Online Update $\rightarrow$ Phát dự báo mới (`24h`/`72h`).
- **Chu kỳ Dài hạn (`15 00 * * *` — 00:15 mỗi ngày UTC+7):** Tổng hợp `Daily Mean / Daily Max PM2.5` ngày hôm qua ($\ge 18/24\text{h}$ hợp lệ) + Crawl dự báo thời tiết 14 ngày $\rightarrow$ Phát dự báo dài hạn (`7d`/`14d`) kèm dải `[P10, P50, P90]`.
- **Chống mất dữ liệu:** Bảng `crawler_runs` trong MySQL lưu watermark để tự động backfill nếu service/container bị gián đoạn.

---

## 2. Khung Cửa sổ Dự báo (Dựa trên Literature Khí quyển)

| Thông số | Nhánh Ngắn hạn (Short-term) | Nhánh Dài hạn (Long-term) |
| :--- | :--- | :--- |
| **Độ phân giải** | Theo giờ (`1h`) | Theo ngày (`1D`: Daily Mean & Daily Max) |
| **Forecast Horizon ($H$)** | Chính: **`24h`** \| Mở rộng: **`72h`** (`t+1, 6, 12, 24, 48, 72`) | Chính: **`7 ngày`** \| Mở rộng: **`14 ngày`** (`d+1, 3, 7, 10, 14`) |
| **Lookback Window ($L$)** | Chính: **`168h` (7 ngày)** *(Ablation: `72h, 168h, 336h`)* | Chính: **`60 ngày`** *(Ablation: `30, 60, 90 ngày`)* |
| **Đầu ra** | Điểm dự báo + `[P10, P50, P90]` | Điểm dự báo + Bắt buộc `[P10, P50, P90]` |

---

## 3. Bốn Nhóm Mô hình Chính thức

| Nhóm | Ứng viên đại diện | Vai trò & Đặc điểm kỹ thuật |
| :--- | :--- | :--- |
| **1. Baseline** | `Seasonal Naive` (`t-24h` / `d-7`), `Dynamic Harmonic SARIMAX` (Kalman `.extend()` $O(1)$) | Mốc sàn bắt buộc tính **`MASE`** và đối chứng thống kê tuyến tính. |
| **2. Machine Learning** | `LightGBM`, `CatBoost` *(Direct Multi-Horizon + Quantile `q10/q50/q90`)* | Khai thác mạnh lag, rolling, vector gió $(u,v)$, `BLH` và Known Future Weather; hỗ trợ `refit()` online. |
| **3. RNN & LSTM** | `Vanilla RNN`, `LSTM` *(Point + Quantile Loss + Stratified Seasonal Replay Buffer)* | Đánh giá tiến hóa mạng hồi quy (vấn đề Vanishing Gradient của RNN vs Cell State/Gating của LSTM) và khả năng học tăng dần chống Catastrophic Forgetting. |
| **4. Chronos (Mở rộng)** | `Chronos-2` (`amazon/chronos-2`: Zero-Shot + Native Covariates & Fine-Tuned) | Time-Series Foundation Model hỗ trợ native cả Past-Only & Known-Future Covariates qua Group Attention & In-Context Learning, xuất trực tiếp phân phối xác suất đa bước. |

---

## 4. Giao thức Chia tập & Đánh giá Công bằng

- **Tầng 1 — 4-Fold Seasonal Expanding-Window CV** (Đông / Xuân / Hè / Thu, Embargo $= H$, khóa cứng Equal Training Cutoff cho mọi mô hình, tối đa 20 trials Optuna HPO, 3 random seeds `42, 102, 2026`).
- **Tầng 2 — 12-Month Hold-out & Prequential Stream Test** (`2025-11` $\rightarrow$ `2026-10`): So sánh `Static Batch` vs `Periodic Retrain` vs `Online + ADWIN + Replay` với `DelayedMaturationQueue` trễ đúng $H$.
- **4 Trục Metrics:**
  1. *Point Accuracy:* `MAE`, `RMSE`, `sMAPE`, `MASE`, `R²`.
  2. *Extreme-Event / AQI Alerts:* `Precision`, `Recall`, `Macro-F1`, `CSI` tại ngưỡng $\ge 55.4$ và $\ge 150.4\,\mu\text{g/m}^3$.
  3. *Probabilistic:* `Pinball Loss` ($q \in \{0.1, 0.5, 0.9\}$), `CRPS`, `PICP` (80% interval).
  4. *Efficiency & Statistical Rigor:* `Train Time`, `Infer Latency p95`, `Peak VRAM`, và **Kiểm định Diebold-Mariano (HLN Newey-West)**.

---

## 5. Lộ trình 5 Milestones

- **M1:** Khôi phục `.venv`, tích hợp OpenAQ v3 + Open-Meteo, xây APScheduler Crawler + Watermark MySQL, nâng cấp Feature Store hỗ trợ 2 nhánh (`1h` & `1D`) + Known Future Covariates + sửa lỗi 13% missing `BLH`.
- **M2:** Xây framework plugin `BaseForecaster`, `cv_splitter.py`, `metrics.py`, `stat_tests.py`; triển khai & benchmark Nhóm 1 (`Baseline`) và Nhóm 2 (`LightGBM`, `CatBoost`).
- **M3:** Triển khai Nhóm 3 (`Vanilla RNN`, `LSTM` Point & Quantile) và Nhóm 4 (`Chronos-2` Zero-Shot & Fine-Tuned) trên Colab GPU; chạy Ablation Study & Diebold-Mariano test.
- **M4:** Hoàn thiện `DelayedMaturationQueue`, `ADWIN`/`Page-Hinkley`, `StratifiedReplayBuffer` chạy Prequential trên 12 tháng Holdout.
- **M5:** Tích hợp FastAPI (`/predict/short`, `/predict/long`, `/feedback`) + Crawler Scheduler + Streamlit Dashboard.
