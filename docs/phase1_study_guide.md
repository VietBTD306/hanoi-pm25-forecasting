# Tài liệu Học tập & Giải phẫu Kỹ thuật — Phase 1
## Hệ thống Dự báo Bụi mịn PM2.5 Hà Nội (End-to-End Multi-step $H=24\text{h}$ & Online Learning)

> **Mục tiêu của Phase 1:** Xây dựng nền móng dữ liệu chuẩn nghiên cứu (Research-grade) và kỹ thuật thực chiến (Production MLOps) cho khu vực **Hà Nội (`21.0285°N, 105.8542°E`)**, đảm bảo **0% Data Leakage** trước khi đưa vào so sánh công bằng các dòng mô hình chuỗi thời gian (ARIMA/SARIMAX, LightGBM/XGBoost, RNN, LSTM, GRU, TCN, DLinear và Online Learning).

---

## 1. Tổng quan Kiến trúc Dữ liệu đã triển khai ở Phase 1

```text
Open-Meteo APIs (Air Quality + ERA5 Weather Archive + Historical Weather Forecast)
        │
        ▼  [1. Căn chỉnh lưới 1 giờ liên tục: align_hourly_grid()]
  Bản đệm Parquet (data/raw/*.parquet)  ◄══►  Docker MySQL 8.0 (pm25_hanoi_db)
        │                                       ├─ raw_observations (Composite B-Tree Index)
        │                                       ├─ weather_forecasts (Chống Exogenous Leakage)
        │                                       ├─ model_predictions (Lưu dự báo t+1..t+24)
        │                                       └─ drift_events (ADWIN / Page-Hinkley)
        ▼
  LeakFreeFeatureStore (src/pm25_hanoi/features/pipeline.py)
   ├─ Bước A: Tách lát quá khứ <= train_end TRƯỚC TIÊN
   ├─ Bước B: CausalTimeSeriesImputer (ffill <= 3h + Bảng trung vị Mùa-Giờ từ Train)
   ├─ Bước C: TimeSeriesFeatureBuilder
   │    ├─ 108 đặc trưng Tabular 2D (Lags, Rolling, EWMA, Wind u/v, BLH, Fourier)
   │    └─ 30 kênh Sequence 3D [t-L+1 : t] cho RNN / LSTM / GRU / TCN / DLinear
   ├─ Bước D: Rào chắn Nhãn Biên Tập (Boundary Horizon Embargo: t + 24h <= split_end)
   └─ Bước E: CausalFeatureScaler (Chỉ fit trên Train, miễn trừ cột cờ nhị phân 0/1)
```

---

## 2. Năm Bài học Kỹ thuật Cốt lõi trong Phase 1

### Bài học 1: Quản lý Môi trường Python cho ML — Vì sao ghim Python 3.12 thay vì 3.15?
- **File tham chiếu:** `pyproject.toml`, `.python-version`
- **Bản chất kỹ thuật:** Các thư viện tính toán khoa học (`NumPy`, `SciPy`, `Scikit-learn`, `Statsmodels`, `LightGBM`, `PyTorch`) có phần lõi viết bằng C/C++/Fortran/Rust và giao tiếp với Python qua **CPython C-API (ABI)**.
- Khi một phiên bản Python quá mới (như 3.15) vừa ra mắt, nhiều thư viện chưa kịp phát hành gói nhị phân biên dịch sẵn (**prebuilt wheel `.whl`**) trên Windows/Linux. Nếu cài trên bản quá mới, trình quản lý gói sẽ cố tải mã nguồn C++ về tự biên dịch và gây lỗi dây chuyền.
- **Quy tắc thực chiến:** Luôn ghim phiên bản ổn định vàng của hệ sinh thái AI/ML hiện tại (`>=3.12,<3.14` trên máy cá nhân và tương thích hoàn toàn với **Google Colab**), kết hợp cấu trúc `src-layout` (`src/pm25_hanoi/`) để code vừa import được ở máy local, vừa đóng gói hoặc đẩy lên Google Colab chạy mượt ngay lập tức.

---

### Bài học 2: Thiết kế Cơ sở Dữ liệu Quan hệ (MySQL 8.0) cho Chuỗi Thời gian
- **File tham chiếu:** `docker-compose.yml`, `docker/init_mysql.sql`, `src/pm25_hanoi/db/models.py`, `src/pm25_hanoi/db/repository.py`
- Với 1 trạm Hà Nội trong 3,8 năm (`2023-01-01` $\rightarrow$ `2026-10-31`), bảng quan trắc có đúng **33.600 dòng**. MySQL 8.0 xử lý cực nhanh nếu tuân thủ 3 nguyên tắc thiết kế sau:

1. **Composite Unique Key kiêm B-Tree Index `(station_id, observed_at)`:**
   ```sql
   CONSTRAINT uq_station_observed_at UNIQUE (station_id, observed_at)
   ```
   Trong InnoDB của MySQL, ràng buộc `UNIQUE` này tự động dựng cấu trúc cây **B+Tree** sắp xếp vật lý/logic theo `station_id` trước rồi đến `observed_at` tăng dần. Nhờ vậy, câu truy vấn cắt lát thời gian chống rò rỉ dữ liệu:
   ```sql
   SELECT * FROM raw_observations
   WHERE station_id = 'hanoi_center' AND observed_at <= '2025-07-01 08:00:00'
   ORDER BY observed_at ASC;
   ```
   sẽ trượt thẳng trên lá của B-Tree (*Index Range Scan*) trong vài mili-giây mà không cần quét toàn bảng (*Full Table Scan*) hay sắp xếp lại (*Filesort*).

2. **Idempotent Bulk Upsert (`INSERT ... ON DUPLICATE KEY UPDATE`):**
   - Trong thực tế vận hành pipeline dữ liệu, script thu thập có thể bị chạy lại do rớt mạng hoặc chạy bù lịch sử.
   - Nếu dùng `INSERT` thường, chương trình sẽ báo lỗi `IntegrityError (1062): Duplicate entry`.
   - Trong `TimeSeriesRepository.upsert_observations()`, ta chia dữ liệu thành từng lô `batch_size = 1000` và dùng cú pháp Upsert của MySQL: *nếu mốc giờ chưa tồn tại thì chèn mới, nếu đã tồn tại thì cập nhật lại các cột giá trị*. Tính chất "chạy 1 lần hay 10 lần đều ra cùng một trạng thái CSDL đúng đắn" được gọi là **Idempotency (Tính lũy đẳng)**.

3. **Xử lý giá trị `NaN` giữa Pandas và MySQL:**
   - Trong Python/IEEE-754, `float('nan')` khác với `None`. Driver SQL nếu nhận trực tiếp `NaN` sẽ báo lỗi cú pháp hoặc ghi sai. Hàm `_clean_nan()` chuyển mọi `NaN`/`Inf` về `None` chuẩn xác trước khi đẩy xuống SQLAlchemy để MySQL ghi nhận đúng `NULL`.

---

### Bài học 3: "Bẫy lệch giờ ngầm" (Hidden Timestamp Gap Bug) khi dùng `.shift(k)`
- **File tham chiếu:** `src/pm25_hanoi/ingestion/open_meteo_client.py` (`align_hourly_grid`)
- **Mô tả lỗi kinh điển:**
  Giả sử bảng dữ liệu tải từ cảm biến bị mất kết nối 3 tiếng từ `01:00` đến `03:00`:
  ```text
  Dòng 10: 2024-12-10 00:00:00 | pm2_5 = 85.0
  Dòng 11: 2024-12-10 04:00:00 | pm2_5 = 62.0   <-- Bị khuyết mất 3 dòng giờ ở giữa!
  ```
  Nếu ta gọi thẳng `df["pm2_5"].shift(24)` để tạo biến trễ "cùng giờ ngày hôm qua", Pandas chỉ đếm **lùi 24 dòng chỉ số** chứ không kiểm tra khoảng cách thời gian $\rightarrow$ mọi dòng sau điểm đứt quãng bị lấy lệch thành **27 tiếng trước**!
- **Cách phòng vệ triệt để:**
  Hàm `align_hourly_grid()` luôn dựng một lưới thời gian liên tục chuẩn từng giờ `pd.date_range(start, end, freq="1h")` rồi ép `.reindex(full_grid)`. Mọi giờ bị rơi mất sẽ biến thành dòng chứa `NaN` nằm đúng tọa độ thời gian, giúp `.shift(24)` luôn trỏ chính xác về $t - 24\text{h}$.

---

### Bài học 4: Đưa Vật lý Khí quyển Hà Nội vào Feature Engineering
- **File tham chiếu:** `src/pm25_hanoi/features/engineering.py`
- Dự báo bụi mịn không chỉ là bài toán khớp số thuần túy mà chịu chi phối trực tiếp bởi khí tượng học đô thị miền Bắc Việt Nam:

1. **Phân rã Vector Gió $(u, v)$ xóa điểm đứt gãy $0^\circ / 360^\circ$:**
   Hướng gió khí tượng $\theta \in [0^\circ, 360^\circ)$ có điểm nhảy bậc tại hướng chính Bắc ($359^\circ \to 0^\circ$). Biến đổi sang tọa độ Đề-các:
   $$u_t = -ws_t \cdot \sin\left(\frac{\pi \cdot \theta_t}{180}\right), \qquad v_t = -ws_t \cdot \cos\left(\frac{\pi \cdot \theta_t}{180}\right)$$
   - Khi $ws_t = 0$ (lặng gió), hướng gió trở nên vô nghĩa và $(u_t, v_t) = (0, 0)$ tự động triệt tiêu nhiễu.
   - Khi **Gió mùa Đông Bắc** tràn về Hà Nội, $v_t < 0$ rõ rệt; khi gió Đông Nam từ biển thổi vào mùa hè mang không khí sạch, $u_t < 0, v_t > 0$.

2. **Độ cao lớp biên khí quyển (`boundary_layer_height` - BLH) & Hệ số thông gió (`ventilation_coef`):**
   - Hãy hình dung bầu khí quyển phía trên Hà Nội như một chiếc hộp có nắp đậy ở độ cao `BLH` (mét).
   - Mùa hè nắng nóng, đối lưu mạnh đẩy nắp hộp lên cao $1.200\text{m} - 2.000\text{m}$ $\rightarrow$ bụi khuếch tán loãng ra.
   - Đêm và sáng sớm mùa đông (tháng 11 – tháng 2), hiện tượng **nghịch nhiệt bức xạ (temperature inversion)** hạ nắp hộp xuống chỉ còn $60\text{m} - 180\text{m}$. Khi `ventilation_coef = wind_speed_10m * boundary_layer_height` sụt giảm đột ngột, toàn bộ khí thải giao thông và dân sinh bị nhốt sát mặt đất làm PM2.5 vọt lên $>150\,\mu\text{g/m}^3$.

3. **Chuỗi sóng hài Fourier (`fourier_day_sin_k`, `fourier_day_cos_k`):**
   - Nhịp sinh hoạt giao thông Hà Nội tạo ra đường cong PM2.5 **2 đỉnh (bimodal)** trong ngày (cao điểm sáng và tối).
   - Khai triển sóng hài bậc $k = 1, 2, 3$:
     $$\sin\left(\frac{2\pi k \cdot \text{hour}}{24}\right), \quad \cos\left(\frac{2\pi k \cdot \text{hour}}{24}\right)$$
     cho phép các mô hình tuyến tính/thống kê như **ARIMA / SARIMAX** xấp xỉ mượt bất kỳ hình dạng chu kỳ phức tạp nào trong ngày và trong năm mà không cần ma trận sai phân mùa vụ $s=24$ cồng kềnh.

---

### Bài học 5: Ba Chốt chặn Chống Rò rỉ Dữ liệu (Anti-Data Leakage Architecture)
- **File tham chiếu:** `src/pm25_hanoi/features/imputer.py`, `scaler.py`, `pipeline.py` và `tests/test_phase1_no_leakage.py`

1. **Điền khuyết Nhân quả (`CausalTimeSeriesImputer`):**
   - Trước khi điền khuyết, lưu lại cột cờ `pm2_5_is_missing` và `raw_missing_count`.
   - Chỉ điền tiến tối đa 3 giờ (`ffill(limit=3)`), **tuyệt đối cấm `bfill()` hoặc `interpolate()` hai đầu**.
   - Nếu khuyết $>3$ giờ, điền bằng bảng trung vị `(tháng, giờ)` được trích xuất **độc quyền từ tập `Train_Init`**.

2. **Rào chắn Nhãn Biên Tập (`Boundary Horizon Embargo` cho bài toán Multi-step $H=24$):**
   - Giả sử ranh giới đóng tập Train là $T_{\text{train\_end}} = \text{2024-12-31 23:00}$.
   - Một mẫu huấn luyện tại mốc gốc $t$ có vector mục tiêu kéo dài tới $t + 24\text{h}$:
     $$\mathbf{y}_t = \left[y_{t+1}, y_{t+2}, \dots, y_{t+24}\right]$$
   - Nếu đưa mốc $t = \text{2024-12-31 12:00}$ vào tập Train, thì thành phần nhãn $y_{t+13}, \dots, y_{t+24}$ sẽ lấy dữ liệu của ngày `2025-01-01` (thuộc tập Validation)!
   - Vì vậy, `LeakFreeFeatureStore` áp đặt điều kiện toán học nghiêm ngặt:
     $$t + H \le T_{\text{train\_end}} \implies t_{\max}^{\text{train}} = \text{2024-12-30 23:00}$$
     và tương tự ở ranh giới Validation $\rightarrow$ Stream Test ($t_{\max}^{\text{val}} = \text{2025-06-29 23:00}$).

3. **Kiểm thử Tấn công Giả lập (`Adversarial Future Perturbation Test`):**
   - Thay vì chỉ đọc code bằng mắt thường để đoán xem có rò rỉ hay không, bài test `test_adversarial_future_perturbation_zero_leakage` chứng minh bằng thực nghiệm:
     - Tính đặc trưng $\mathbf{X}_{\text{orig}}$ trên chuỗi gốc.
     - Phá hủy toàn bộ dữ liệu sau mốc $t_{\text{probe}}$ thành `999,999.0`, `-273.15` và `NaN` rồi tính lại $\mathbf{X}_{\text{corrupted}}$.
     - Khẳng định sai số tuyệt đối trên toàn bộ vùng $\le t_{\text{probe}}$ bằng **đúng 0.0 (`atol=0.0`)** cho cả bảng Tabular 2D lẫn Tensor Sequence 3D!

---

## 3. Tóm tắt Bộ Dữ liệu Thực tế Hà Nội sau Phase 1

- **Tổng thời gian:** `2023-01-01 00:00` $\rightarrow$ `2026-10-31 23:00` (**33.600 giờ** liên tục).
- **Phân chia tập dữ liệu chuẩn (cùng gốc thời gian $t$ cho mọi mô hình):**
  - `Train_Init`: **17.352 mẫu** (`2023-01-08 00:00` $\rightarrow$ `2024-12-30 23:00`) — Trung bình PM2.5 = $41.55\,\mu\text{g/m}^3$, Độ lệch chuẩn = $24.15\,\mu\text{g/m}^3$.
  - `Val_Tuning`: **4.320 mẫu** (`2025-01-01 00:00` $\rightarrow$ `2025-06-29 23:00`).
  - `Stream_Test`: **11.688 mẫu** (`2025-07-01 00:00` $\rightarrow$ `2026-10-30 23:00`).
- **Không gian đặc trưng đầu ra:**
  - **Tabular 2D (`LightGBM`, `XGBoost`, `River`, `SARIMAX exog`):** `108` đặc trưng nhân quả.
  - **Sequence 3D (`Vanilla RNN`, `LSTM`, `GRU/BiGRU`, `TCN`, `DLinear`):** Tensor `(N, 168, 30)` (nhìn lại 168 giờ = 7 ngày quá khứ trên 30 kênh vật lý & lịch thời gian).

---

## 4. Các lệnh CLI thường dùng trong Phase 1

```powershell
# 1. Chạy bộ Unit Test kiểm chứng 0% Data Leakage
.\.venv\Scripts\pytest.exe

# 2. Khởi động MySQL 8.0 (cổng 3307) & Adminer Web UI (cổng 8080) khi đã bật Docker Desktop
docker compose up -d

# 3. Đẩy dữ liệu Hà Nội từ file Parquet đã tải sẵn vào MySQL (chỉ mất vài giây)
.\.venv\Scripts\python.exe scripts/ingest_hanoi.py --from-parquet-cache

# 4. Kiểm tra và xuất thống kê các tập Train / Val / Stream_Test
.\.venv\Scripts\python.exe scripts/verify_feature_store.py
```
