# So sánh Thực nghiệm Các Mô hình SOTA Dự báo Bụi mịn PM2.5 tại Hà Nội

Nghiên cứu áp dụng các mô hình dự báo chuỗi thời gian SOTA gần đây (`PatchTST`, `iTransformer`, `Chronos-2`) vào bài toán dự báo nồng độ bụi mịn **PM2.5 Hà Nội theo giờ (24 giờ tới)** và so sánh công bằng với **Baseline** cùng các mô hình truyền thống (`LightGBM`, `LSTM`) trên cùng một bộ dữ liệu tĩnh đóng băng (**Track A — 33.600 giờ**).

## 6 Mô hình So sánh Chính thức (Cùng bài toán `168h -> 24h`)

| Nhóm | Mô hình | Vai trò trong nghiên cứu |
| :--- | :--- | :--- |
| **1. Baseline** | `Seasonal Naive (24h)` | Mốc sàn bắt buộc để tính `MASE` và kiểm định thống kê. |
| **2. ML truyền thống** | `LightGBM` *(Direct 24h)* | Đại diện Tabular ML khai thác đặc trưng vật lý (`BLH`, vector gió, Fourier, NWP). |
| **3. DL truyền thống** | `LSTM` *(PyTorch)* | Đại diện mạng hồi quy cổ điển dùng phổ biến trong các nghiên cứu PM2.5 trước đây. |
| **4. SOTA Transformer (2023–2024)** | `PatchTST`, `iTransformer` *(ICLR 2024)* | Đại diện Transformer chuỗi thời gian hiện đại (patching & inverted cross-variate attention). |
| **5. SOTA Foundation Model (2025–2026)** | `Chronos-2` *(Zero-Shot, tùy chọn Fine-Tune)* | Time-Series Foundation Model mới hỗ trợ native biến khí tượng ngoại sinh. |

## Giao thức Thực nghiệm Chống Data Leakage

- **Dữ liệu đóng băng (`data/frozen/v1/`):** `33.600` giờ Hà Nội (`2023-01-01` $\rightarrow$ `2026-10-31`, khóa SHA256), `Spike-Safe QC`, `RobustScaler`, nhãn đánh giá lấy từ `pm2_5` gốc (không impute `y`).
- **Chia tập Strict Temporal Split (Embargo `24h`):** `Train` (`2023–2024`: `17.352`), `Val` (`01–10/2025`: `7.272`), `Test` (`11/2025–10/2026`: `8.736` — đủ 4 mùa).
- **4 Chỉ số Chính:** `MAE`, `RMSE`, `MASE` (tổng 24h + theo mốc `t+1, 6, 12, 24`) và `F1` cảnh báo ngưỡng Xấu ($\ge 55{,}4\,\mu\text{g/m}^3$), kèm phân rã 4 mùa trên tập Test & kiểm định Diebold-Mariano với Baseline.

## Khởi chạy nhanh

```powershell
# 1. Chạy bộ kiểm thử chống Data Leakage & giao thức (14/14 tests)
.\.venv\Scripts\pytest.exe

# 2. Kiểm chứng Feature Store trên Track A đóng băng
.\.venv\Scripts\python.exe scripts\verify_feature_store.py

# 3. Chạy Benchmark trên tập Test 12 tháng
.\.venv\Scripts\python.exe experiments\run_benchmark.py --models seasonal_naive --horizon 24
```

Xem chi tiết kế hoạch tại [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) và slide báo cáo tại [docs/Slide_Chot_De_Tai_PM25_Hanoi.pdf](docs/Slide_Chot_De_Tai_PM25_Hanoi.pdf).
