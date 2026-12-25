# Bảng Giải Thích Thuật Ngữ Chuỗi Thời Gian & Dự Báo PM2.5

Tài liệu này giải thích ngắn gọn, dễ hiểu các thuật ngữ chuyên ngành xuất hiện trong slide và mã nguồn của đề tài **Dự báo bụi mịn PM2.5 tại Hà Nội**.

---

## 1. Kiến thức nền về bài toán Chuỗi thời gian (Time Series)

### Chuỗi thời gian (Time Series)
Dữ liệu được ghi nhận **liên tiếp theo các mốc thời gian cố định** (trong đề tài này là mỗi **1 giờ** đo 1 lần, từ `01/01/2023` đến `31/10/2026`, tổng cộng `33.600 giờ`).
- Khác với dữ liệu bảng thông thường (có thể xáo trộn ngẫu nhiên các dòng), chuỗi thời gian **tuyệt đối không được xáo trộn**, vì thứ tự quá khứ → hiện tại → tương lai mang thông tin nhân quả.

### Tự tương quan (Autocorrelation) & Mùa vụ (Seasonality)
- **Tự tương quan:** Nồng độ PM2.5 lúc 10h sáng có liên hệ rất chặt với lúc 9h sáng và 8h sáng.
- **Mùa vụ:** Dữ liệu lặp lại theo chu kỳ — chu kỳ **ngày (24h)** (cao điểm giao thông sáng/tối, nghịch nhiệt ban đêm) và chu kỳ **năm (4 mùa)** (Hà Nội ô nhiễm cao vào mùa Đông/Xuân, thấp hơn vào mùa Hè).

### Bài toán `168h → 24h` (Lookback, Horizon, Forecast Origin, Sliding Window)
Đây là cách phát biểu ngắn gọn của bài toán **dự báo đa bước (Multi-step Forecasting)**:
- **Mốc hiện tại / Mốc phát dự báo ($t_0$ — Forecast Origin):** Thời điểm bạn đứng để bấm nút dự báo (ví dụ: 08:00 sáng hôm nay).
- **Cửa sổ quá khứ ($L = 168\text{h}$ — Lookback Window):** Lấy liên tục **168 giờ gần nhất** tính lùi từ $t_0$ (đúng bằng **7 ngày = 1 tuần** để mô hình thấy đủ cả chu kỳ ngày và chu kỳ thứ Hai–Chủ Nhật).
- **Tầm dự báo ($H = 24\text{h}$ — Forecast Horizon):** Dự báo liên tiếp **24 giá trị PM2.5 cho 24 giờ tới** ($t_0+1\text{h}, t_0+2\text{h}, \dots, t_0+24\text{h}$).
- **Cửa sổ trượt (Sliding Window):** Sau khi tạo xong mẫu ở mốc 08:00, ta dịch mốc $t_0$ sang 09:00, lấy tiếp 168 giờ quá khứ mới để dự báo 24 giờ mới — trượt liên tục qua toàn bộ tập dữ liệu để tạo hàng chục nghìn mẫu huấn luyện.

> **Tóm lại:** `168h → 24h` nghĩa là **nhìn 7 ngày quá khứ (168 giờ) để đoán trước 1 ngày tương lai (24 giờ)**.

---

## 2. Biến mục tiêu & Biến ngoại sinh

### Biến mục tiêu (Target)
Là đại lượng duy nhất ta cần dự báo: **`pm2_5`** ($\mu\text{g/m}^3$).

### Biến ngoại sinh (Exogenous Variables / Covariates)
Là các yếu tố **bên ngoài** (không phải `pm2_5`) nhưng có tác động trực tiếp làm PM2.5 tăng hoặc giảm. Trong Time Series, biến ngoại sinh được chia làm **2 loại rất quan trọng**:

1. **Biến ngoại sinh quá khứ (Past / Historical Covariates):**
   - Chỉ biết được giá trị **từ quá khứ đến hiện tại $t_0$** (tương lai chưa đo được).
   - Trong đề tài: 4 khí phụ trợ (`pm10`, `no2`, `co`, `o3`) và 7 biến khí tượng quan trắc (`temperature_2m`, `relative_humidity_2m`, `surface_pressure`, `precipitation`, `wind_speed_10m`, `wind_direction_10m`, `boundary_layer_height`).
2. **Đặc trưng lịch biết trước (Deterministic Calendar Features):**
   - Biết trước tự nhiên cho khoảng tương lai $t_0+1 \dots t_0+24\text{h}$ mà không phụ thuộc mô hình bên ngoài: giờ trong ngày (`0..23`), thứ trong tuần, tháng/mùa (mã hóa chu kỳ Fourier $\sin/\cos$).
   - **Lưu ý thiết kế (Pure Past-Only):** Đề tài chủ động **không dùng dự báo thời tiết NWP tương lai** để đảm bảo 100% mô hình dự báo độc lập từ dữ liệu quan trắc quá khứ, không phụ thuộc mô hình dự báo ngoài và đảm bảo công bằng tuyệt đối giữa cả 6 mô hình.

---

## 3. Thuật ngữ khí tượng & nguồn dữ liệu

- **CAMS / ERA5:** Các bộ dữ liệu tái phân tích khí quyển và chất lượng không khí chuẩn châu Âu (ECMWF), được cung cấp qua API Open-Meteo.
- **NWP (Numerical Weather Prediction — khái niệm tham khảo):** Mô hình dự báo thời tiết bằng phương trình vật lý khí quyển; đề tài chủ động lược bỏ nguồn này để đánh giá năng lực dự báo **độc lập hoàn toàn từ quá khứ (Past-Only)** của các mô hình Time Series.
- **BLH (Boundary Layer Height — Độ cao lớp biên khí quyển):** Chiều cao của tầng không khí sát mặt đất nơi bụi và khí thải có thể khuếch tán (`r = -0,40` với `PM2.5` tại Hà Nội; ban ngày TB ~951m, ban đêm tụt xuống ~222m). Đo thực tế bằng **bóng thám không (Radiosonde)**, **LiDAR/Ceilometer** hoặc **tái phân tích ERA5**.
  - Khi **BLH thấp** (đặc biệt ban đêm mùa đông, hiện tượng **nghịch nhiệt** — *Temperature Inversion*), bụi bị tích tụ sát mặt đất khiến PM2.5 tăng vọt đột ngột (tới `232,8 µg/m³`).
- **Frozen Dataset & SHA256 (`manifest.json`):** Đóng băng bộ dữ liệu cố định và lưu mã băm `SHA256` để đảm bảo dữ liệu không bị thay đổi vô tình giữa các lần chạy thực nghiệm (tái lập 100%).

---

## 4. Chống rò rỉ dữ liệu & Tiền xử lý

### Rò rỉ dữ liệu thời gian (Data Leakage)
Là lỗi để thông tin từ **tương lai** vô tình lọt vào quá trình huấn luyện hoặc chuẩn hóa, khiến kết quả trên tập kiểm thử cao bất thường nhưng chạy thực tế lại sai nặng. Ví dụ thường gặp:
- Chia Train/Test ngẫu nhiên (random split) thay vì cắt theo dòng thời gian.
- Fit `Scaler` (tính trung bình/độ lệch chuẩn) hoặc điền khuyết dữ liệu (interpolation) trên toàn bộ tập dữ liệu trước khi tách Train/Test.

### Khoảng đệm cách ly (Embargo = 24h)
Là khoảng thời gian **bỏ trống ở ranh giới** giữa tập `Train – Val` và `Val – Test`.
- **Tại sao phải có Embargo = 24h?**
  Giả sử mẫu cuối cùng của tập `Train` đứng ở mốc $t_{\text{end}}$ (23:00 ngày 31/12/2024). Nhãn $y$ mà mẫu này dùng để học là 24 giờ tiếp theo (`00:00 → 23:00 ngày 01/01/2025`).
  ```text
  [ ... TRAIN ... | t_end ] ===(nhãn y: 24h tới)===>
                            [  EMBARGO 24h bỏ trống  ] [ VAL bắt đầu từ đây ... ]
  ```
  Nếu tập `Val` bắt đầu ngay lập tức tại `00:00 ngày 01/01/2025`, dữ liệu đầu vào của `Val` sẽ trùng đúng 24 giờ mà mô hình vừa được xem đáp án trong `Train` → gây rò rỉ. Chừa trống đúng **24 giờ (`Embargo = H`)** giúp cắt đứt hoàn toàn phần chồng lấn này.

### Spike-Safe QC, CausalImputer, RobustScaler
- **Spike-Safe QC (Quality Control bảo toàn đỉnh):** Chỉ loại bỏ các giá trị vô lý về mặt vật lý (`< 0`, `> 1000 µg/m³`, cảm biến treo cứng `> 12h`), **không** dùng IQR/Z-score cắt ngoại lai vì sẽ xóa mất các đợt ô nhiễm nặng thật sự.
- **CausalImputer (Điền khuyết nhân quả):** Chỉ dùng dữ liệu **quá khứ** để điền ô bị khuyết (ví dụ `BLH` khuyết 13%), tuyệt đối không nhìn sang giờ tương lai, và **không** điền khuyết nhãn $y$ khi chấm điểm.
- **RobustScaler:** Chuẩn hóa dữ liệu bằng Trung vị (Median) và IQR thay vì Mean/Std, giúp ổn định hơn khi dữ liệu lệch phải mạnh (`skew = 1,57`). Chỉ `fit` trên tập Train.

---

## 5. Chỉ số đánh giá (Metrics) & Kiểm định

- **MAE (Mean Absolute Error):** Sai số tuyệt đối trung bình (đơn vị $\mu\text{g/m}^3$), dễ hiểu trực tiếp mức sai lệch trung bình mỗi giờ.
- **RMSE (Root Mean Squared Error):** Căn bậc hai sai số bình phương trung bình — phạt nặng các sai số lớn (như dự báo hụt đỉnh ô nhiễm).
- **MASE (Mean Absolute Scaled Error):** Tỷ số giữa `MAE` của mô hình chia cho `MAE` của mốc sàn `Seasonal Naive` trên tập Train. **`MASE < 1`** nghĩa là mô hình giỏi hơn cách đoán đơn giản lấy lại ngày hôm qua.
- **F1 (ngưỡng Xấu $\ge 55{,}4\,\mu\text{g/m}^3$):** Chuyển dự báo thành bài toán cảnh báo nhị phân (Có/Không vượt ngưỡng Xấu theo chuẩn US-EPA) để đo khả năng **bắt đỉnh ô nhiễm** — khắc phục điểm mù của MAE.
- **Dự báo phân vị (`[P10, P50, P90]`):** Thay vì chỉ đưa ra 1 con số, mô hình đưa ra dải xác suất: `P50` là mức trung vị, `P90` là biên trên (90% khả năng giá trị thật nằm dưới mức này — rất hữu ích để cảnh báo sớm rủi ro đỉnh cực đoan).
- **Pinball Loss & PICP\_80:** Các chỉ số đo chất lượng dự báo xác suất (`PICP_80` kiểm tra xem khoảng `[P10, P90]` có ôm trúng khoảng 80% giá trị thực tế hay không).
- **Kiểm định Diebold-Mariano (DM Test):** Kiểm định thống kê xác nhận xem mô hình A tốt hơn mô hình B là **có ý nghĩa thống kê thật sự** hay chỉ do may mắn ngẫu nhiên.

---

## 6. Các nhóm mô hình trong Benchmark

- **Seasonal Naive (24h):** Mốc sàn đơn giản nhất — lấy đúng giá trị PM2.5 của **24 giờ trước** làm dự báo cho hôm nay. Mọi mô hình AI đều phải đánh bại mốc này.
- **LightGBM (Direct 24h):** Mô hình cây quyết định tăng cường (GBDT) dùng dữ liệu dạng bảng 2D (gồm các đặc trưng trễ `lag`, trung bình trượt `rolling` và dự báo NWP); huấn luyện trực tiếp cho từng bước dự báo.
- **LSTM:** Mạng nơ-ron hồi quy cổ điển xử lý chuỗi tuần tự, là chuẩn đối chiếu phổ biến trong các bài báo dự báo PM2.5 trước đây.
- **PatchTST (ICLR 2023) & iTransformer (ICLR 2024):** Hai kiến trúc Transformer SOTA cho chuỗi thời gian. `PatchTST` gom các giờ thành từng đoạn (*patch*) xử lý độc lập từng kênh để giảm nhiễu; `iTransformer` đảo ngược chiều Attention để học tương tác chéo giữa các biến (`PM2.5 ↔ BLH, gió, độ ẩm`).
- **Foundation Model (`Chronos-2`):** Mô hình nền tảng chuỗi thời gian được tiền huấn luyện (pre-trained) trên lượng dữ liệu khổng lồ đa miền (tương tự như LLM trong ngôn ngữ):
  - **Zero-Shot:** Mang mô hình đã tiền huấn luyện vào dự báo ngay trên tập Test Hà Nội mà **không cần huấn luyện lại**.
  - **Fine-Tuning:** Huấn luyện tinh chỉnh thêm trên tập Train Hà Nội để thích nghi sâu hơn với khí hậu miền Bắc.
  - **Group Attention:** Cơ chế trong `Chronos-2` cho phép tích hợp trực tiếp (native) cả biến mục tiêu lẫn biến ngoại sinh quá khứ và tương lai.
