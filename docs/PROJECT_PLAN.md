# Kế hoạch Nghiên cứu & Thực nghiệm Tinh gọn (v3.1 — Finalized)
## Áp dụng & So sánh Các Mô hình SOTA Dự báo Bụi mịn PM2.5 tại Hà Nội

---

## 1. Mục tiêu & Câu hỏi Nghiên cứu
- **Bài toán duy nhất:** Dùng lịch sử **`168 giờ` (7 ngày)** gồm PM2.5, khí phụ trợ và khí tượng để dự báo nồng độ **PM2.5 theo giờ trong `24 giờ` tới** (`t+1, t+6, t+12, t+24`) tại Hà Nội.
- **2 Câu hỏi Nghiên cứu trọng tâm:**
  1. **RQ1 (Hiệu năng SOTA vs. Mô hình trước):** Trên cùng bài toán PM2.5 Hà Nội, các kiến trúc SOTA gần đây (`PatchTST`, `iTransformer`, `Chronos-2`) cải thiện bao nhiêu so với Baseline (`Seasonal Naive`) và các mô hình truyền thống (`LightGBM`, `LSTM`) về cả sai số điểm (`MAE/RMSE/MASE`) lẫn cảnh báo ngưỡng Xấu (`F1 >= 55,4 µg/m³`)?
  2. **RQ2 (Độ ổn định theo mùa & Đỉnh cực đoan):** Các mô hình thể hiện ra sao giữa mùa ô nhiễm cao (Đông/Xuân) và mùa thấp (Hè/Thu) trên tập Test 12 tháng, đặc biệt trong các đợt PM2.5 tăng vọt?

---

## 2. Bộ dữ liệu Tĩnh Đóng băng (Frozen Track A v1)
- **Đường dẫn:** `data/frozen/v1/` (`33.600` giờ, `2023-01-01` $\rightarrow$ `2026-10-31`, khóa SHA256 trong `manifest.json`).
- **Tiền xử lý chống Data Leakage:**
  - `Spike-Safe QC`: Chỉ loại lỗi cảm biến bất khả thi (`< 0`, `> 1000 µg/m³`, `flatline > 12h`), không dùng IQR/Z-score cắt đỉnh thật.
  - `CausalTimeSeriesImputer`: Điền khuyết 3 tầng nhân quả cho đầu vào $X$ + cờ `blh_is_missing` (xử lý 13,0% BLH khuyết); **không impute nhãn $y$**.
  - `RobustScaler`: Chỉ fit trên tập `Train` (`<= 2024-12-31`).

---

## 3. Thiết kế Thực nghiệm & 6 Mô hình Cốt lõi
- **Strict Temporal Split (Embargo `24h`):**
  - `Train`: `2023-01-01` $\rightarrow$ `2024-12-31` (`17.352` mẫu)
  - `Val`: `2025-01-01` $\rightarrow$ `2025-10-31` (`7.272` mẫu — chọn siêu tham số / early stopping)
  - `Test`: `2025-11-01` $\rightarrow$ `2026-10-31` (`8.736` mẫu — 12 tháng đủ 4 mùa)
- **6 Mô hình đại diện:**
  1. `Seasonal Naive (24h)` *(Baseline)*
  2. `LightGBM` *(ML truyền thống — Direct 24h)*
  3. `LSTM` *(DL truyền thống — PyTorch)*
  4. `PatchTST` *(SOTA Transformer 2023 — `neuralforecast`)*
  5. `iTransformer` *(SOTA Transformer ICLR 2024 — `neuralforecast`)*
  6. `Chronos-2` *(SOTA Foundation Model 2025–2026 — Zero-Shot, tùy chọn Fine-Tune)*
- **Đánh giá:** `MAE`, `RMSE`, `MASE` (tổng 24h + `t+1, 6, 12, 24`), `F1` ($\ge 55{,}4\,\mu\text{g/m}^3$), phân rã 4 mùa trên tập Test 12 tháng, biểu đồ case-study đỉnh ô nhiễm và kiểm định Diebold-Mariano với Baseline.

---

## 4. Lộ trình 4 Giai đoạn (Chạy gọn trên Colab Free T4 GPU)
- **GĐ 1 (Hoàn thành 100%):** Đóng băng Track A v1, xây Feature Store chống Leakage, khung Metrics + Diebold-Mariano, `14/14` unit tests passed và chạy xong mốc sàn `Seasonal Naive (24h)` (`MAE = 19,11`, `RMSE = 27,66`, `F1 = 0,635`).
- **GĐ 2 (Tiếp theo):** Chạy `LightGBM` và `LSTM` trên cùng phép chia `Train / Val / Test`.
- **GĐ 3 (SOTA Colab GPU):** Triển khai `PatchTST`, `iTransformer` (`neuralforecast`) và `Chronos-2` (`chronos-forecasting`) trên Colab T4.
- **GĐ 4 (Phân tích & Báo cáo):** Tổng hợp bảng so sánh 6 mô hình, phân tích theo 4 mùa & đợt đỉnh cực đoan, kiểm định Diebold-Mariano và hoàn thiện báo cáo đồ án.
