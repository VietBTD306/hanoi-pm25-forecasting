# Phản biện đồ án dự báo PM2.5 Hà Nội

Phản biện báo cáo của Bùi Trần Đức Việt, soạn bởi Claude, 25/12/2026

Bản phản biện chỉ dựa trên `main.pdf`. Không có code hay dữ liệu đi kèm, nên **chưa kiểm chứng được** pipeline, 14 unit test hay các con số thực nghiệm.

**Kết luận chung:** khung đồ án tốt, nhưng có vài lỗi làm một số kết luận chính chưa đứng vững. Nếu chấm bản hiện tại, ước khoảng 6,5–7/10 (ước lượng chủ quan, không theo rubric của trường).

## 1. Đánh giá tổng quan

| Mặt | Nhận xét |
| --- | --- |
| Bài toán, mục tiêu | Phát biểu rõ, ràng buộc past-only tốt. Thiếu chương mở đầu, câu hỏi nghiên cứu, đóng góp và nghiên cứu liên quan. |
| Dữ liệu, phương pháp | Chia tập theo thời gian hợp lý. **Không nêu nguồn dữ liệu**, xử lý BLH có vấn đề lớn. |
| Thực nghiệm, kết quả | Đủ 4 nhóm mô hình, có kiểm định DM. Thiết kế gốc dự báo làm lẫn chân trời với giờ trong ngày. |
| Phân tích, thảo luận | Nhiều khẳng định vượt quá hoặc trái với chính số liệu. |
| Trình bày | Gọn, công thức đầy đủ. Lý thuyết giáo khoa chiếm nhiều, một số hình khó đọc. |

**Điểm mạnh:** có ý thức chống rò rỉ, có baseline, test trọn 12 tháng, có DM và chẩn đoán phần dư, báo cáo thẳng rằng PatchTST và LightGBM không khác biệt có ý nghĩa.

**Lỗ hổng lớn nhất:** thiết kế đánh giá theo chân trời, phân rã STL hỏng, BLH khuyết liền 6 tháng, nguồn dữ liệu không rõ.

## 2. Các chỗ cần sửa

### Bắt buộc sửa

**B1. Chân trời h bị trùng hoàn toàn với giờ trong ngày (tr.11, 23–24).**

364 gốc cách nhau đúng 24h, nên mỗi h luôn rơi vào cùng một giờ. Bằng chứng: sai số Seasonal Naive (y\<sub>t+h\</sub> − y\<sub>t+h−24\</sub>) về bản chất không phụ thuộc h, nhưng MAE\<sub>1\</sub> = 25,13 còn MAE\<sub>12\</sub> = 11,91. Chênh lệch đó là do giờ trong ngày. Vì vậy Hình 4.1 và các nhận xét ngắn hạn/dài hạn chưa hợp lệ.

*Sửa:* đánh giá với gốc trượt mỗi 1h (mô hình đã train chỉ cần suy luận lại). Báo cáo riêng theo h và theo giờ phát dự báo.

**B2. Nhận xét trái với Bảng 4.1 (tr.23).**

Báo cáo viết PatchTST và LightGBM dẫn đầu rõ rệt ở trung và dài hạn. Tại h = 12, Seasonal Naive (11,91) lại **không thua** PatchTST (11,92, gần như hòa) và tốt hơn Chronos (13,11). iTransformer (11,70) còn hơn cả PatchTST. Khoảng cách PatchTST–Chronos tại h = 12 chỉ 1,19, không đủ chứng minh khoảng cách mở rộng nhất ở h ≥ 12.

*Sửa:* viết lại sau khi làm B1, dùng MAE trung bình theo dải h (1–6, 7–12, 13–24).

**B3. Phân rã STL hỏng (tr.9, Hình 2.3).**

- Phần dư bằng đúng 0 trong gần cả năm 2023 và cả đoạn từ cuối 2025.
- Đường mùa vụ chứa gần như toàn bộ nhiễu ngắn hạn.
- Văn bản nói không có xu hướng đơn điệu, trong khi hình cho thấy trend **tăng liên tục** từ khoảng 42 lên 50.

Do đó F\<sub>T\</sub> = 0,047 và F\<sub>S\</sub> = 0,282 không đáng tin. Nguyên nhân nhiều khả năng là chu kỳ 365 ngày với chưa đủ 4 chu kỳ và cửa sổ mùa vụ mặc định quá nhỏ.

*Sửa:* dùng `seasonal` rất lớn, hoặc mô hình hóa mùa vụ năm bằng Fourier rồi STL chu kỳ tuần. Có thể thêm MSTL (24h, 168h) trên dữ liệu giờ. Tính lại hai chỉ số.

**B4. BLH khuyết thành một khối liền (tr.7–8, 11).**

Hình 2.2d cho thấy BLH mất gần 100% trong khoảng 01–06/2024. 4.368 giờ đúng bằng 182 ngày, và toàn bộ nằm trong Train, tức khoảng **25% tập Train** chứ không chỉ 13%. Forward-fill 3h gần như vô dụng. Cờ `blh_is_missing` thực chất đánh dấu nửa đầu 2024 và không xuất hiện ở Test. CCF và Granger của BLH cũng bị ảnh hưởng.

*Sửa:* nêu rõ sự việc, lấy lại dữ liệu nếu được, bỏ cờ, và chạy ablation có/không BLH.

**B5. Không nêu nguồn dữ liệu (tr.6).**

Tên biến và tọa độ khiến người đọc **nghi** dữ liệu lấy từ Open-Meteo/CAMS, tức đầu ra mô hình khí quyển chứ không phải trạm đo. Đây là suy đoán cần xác minh. Nếu đúng, miền toàn cầu của CAMS [có độ phân giải 0,4° (\~45 km), bước 3 giờ](https://open-meteo.com/en/docs/air-quality-api), và Open-Meteo mặc định [nội suy về bước 1 giờ](https://open-meteo.com/en/docs/model-updates). Khi đó:

- Gọi là quan trắc tại trung tâm Hà Nội là sai.
- Giá trị tại giờ t có thể được nội suy từ mốc sau t, tức có nguy cơ **rò rỉ tương lai**.
- ρ(1) = 0,972 và sai số ngắn hạn có thể đẹp hơn thực tế.

*Sửa:* ghi rõ API, miền mô hình, ngày tải. Kiểm tra nội suy. Nếu có thể, đối chiếu với một trạm đo thật.

**B6. Kết luận không có số liệu đỡ.**

| Vị trí | Khẳng định | Thực tế | Cách sửa |
| --- | --- | --- | --- |
| tr.29, mục 1 | Cả 9 biến ngoại sinh đều Granger | Có 11 biến, Bảng 2.3 chỉ có 6 | Đưa đủ 11 biến |
| tr.29, mục 2 | Cả 4 nhóm hơn Seasonal Naive, p < 10⁻¹⁶ | Thiếu DM cho iTransformer | Bổ sung cặp này |
| tr.26 | LightGBM hơn iTransformer có ý nghĩa | Bảng 4.2 không có cặp này | Bổ sung cặp này |
| tr.28 | Shapiro p < 10⁻⁸ ở mọi mô hình | Seasonal Naive là 1,41×10⁻⁶ | Sửa ngưỡng |
| tr.27 | Chỉ nêu baseline bị bác bỏ Ljung–Box | LightGBM cũng bị (p = 0,047), lệch trung bình +2,67 | Nêu và phân tích |

**B7. Ljung–Box đang kiểm tra 24 ngày, không phải 24 giờ (tr.26–28).**

Chuỗi phần dư h = 1 có một điểm mỗi ngày (trục Hình 4.4d ghi đơn vị ngày). Nó không chứng minh đã khai thác hết cấu trúc theo giờ.

*Sửa:* chẩn đoán trên gốc trượt 1h. Đổi cụm khai thác gần như triệt để thành chưa phát hiện tự tương quan.

**B8. So sánh mô hình chưa công bằng, chưa tái lập được (tr.11, 18–19).**

- Số kênh không khớp: 31 (tr.11), 30 ngoại sinh (Hình 3.2), 26 (iTransformer).
- PatchTST đã được thêm nhánh MLP với trọng số 0,25 không giải thích, nên chưa biết nó thắng nhờ patching hay nhờ nhánh phụ.
- Thiếu siêu tham số, epoch, early stopping, seed, phần cứng.
- Không rõ có huấn luyện lại trên Train+Val không. Nếu không, mô hình bỏ phí 10 tháng gần nhất.

*Sửa:* thêm bảng cấu hình, ablation nhánh MLP, chạy 3–5 seed.

**B9. Hình 4.3 ghi đỉnh mùa Đông cho tháng 9 (tr.25).**

Sửa tiêu đề. Đồng thời kiểm tra đỉnh 215 µg/m³ có phải lỗi dữ liệu không.

### Nên sửa

- **Tóm tắt (tr.i):** chưa có kết quả nào. Thêm MAE, F1, kết luận DM. Câu về nhiều nghiên cứu gây rò rỉ cần trích dẫn.
- **Mùa vụ (tr.7):** nhận định Đông–Xuân (tháng 11–4) cao bị nói quá, vì trên Hình 2.2c trung vị tháng 8 cao hơn tháng 2, 3, 11.
- **Ngưỡng 55,4 (tr.22):** theo US EPA, 55,4 là cận trên của mức không tốt cho nhóm nhạy cảm, mức Xấu bắt đầu từ 55,5. Ngưỡng này dành cho trung bình 24h. Nên giải thích và cân nhắc VN\_AQI.
- **ADF/KPSS (tr.12):** ghi p của KPSS là ≤ 0,01. Hai kiểm định cùng bác bỏ chưa tự chứng minh là do mùa vụ.
- **CCF, Granger (tr.5, 9, 13):** bỏ chữ nhân quả theo nghĩa vật lý. CCF trên chuỗi còn mùa vụ dễ tương quan giả, nên tiền làm trắng. Đổi ký hiệu F\<sub>1\</sub> của Granger để khỏi nhầm với F1-score.
- **Phân tích mùa (tr.25):** giải thích nhờ RevIN, nhờ đặc trưng ngưỡng mới là giả thuyết. Ghi có thể hoặc làm ablation.
- **DM:** nêu chuỗi d\<sub>t\</sub> gồm 364 hay 8.736 điểm và độ trễ Newey–West. Không có ý nghĩa không đồng nghĩa tương đương. Chênh lệch 14,12 − 14,03 là 0,09 (báo cáo ghi 0,08, kiểm tra làm tròn).
- **Hình 2.1, 2.5, 4.1, 4.2:** đưa chú giải ra ngoài vùng vẽ, tăng cỡ chữ.
- **Văn phong:** giảm các từ tuyệt đối, 100%, trọn vẹn, SOTA.

## 3. Hướng nâng điểm

**Tốn ít công, tác động rõ** (xếp theo thứ tự nên làm):

1. Sửa B6, B9 và viết lại tóm tắt.
2. Thêm chương mở đầu 2–3 trang: bối cảnh, 3 câu hỏi nghiên cứu, đóng góp, nghiên cứu liên quan.
3. Thêm Precision và Recall cho cảnh báo. Với cảnh báo ô nhiễm, bỏ sót quan trọng hơn MAE.
4. Báo cáo pinball loss và độ phủ P10–P90. Phân vị đã được huấn luyện (tr.16) nhưng chưa trình bày kết quả.
5. Chuyển bớt lý thuyết Transformer, tính dừng sang phụ lục.

**Công vừa, giá trị cao:**

- **Ablation past-only:** chỉ PM2.5 → thêm khí → thêm khí tượng. Báo cáo hiện dùng Chronos làm đối chứng, nhưng khác cả kiến trúc lẫn dữ liệu huấn luyện nên không tách được đóng góp của covariates.
- **Baseline mạnh hơn:** khí hậu học theo giờ, Ridge hoặc DLinear, SARIMA. Hội đồng dễ hỏi vì sao phân tích ACF/PACF mà không có ARIMA.
- **Phân tích đỉnh:** MAE, bias, recall riêng cho các giờ trên ngưỡng và trên 150 µg/m³.
- **Mục ý nghĩa thực tiễn:** cảnh báo trước được bao nhiêu giờ, tỷ lệ báo động giả, dữ liệu có sẵn đúng lúc khi vận hành không.

## 4. Lộ trình

### Ngắn hạn, để kịp nộp và bảo vệ

| Thứ tự | Kỹ thuật | Báo cáo |
| --- | --- | --- |
| 1 | Xác minh nguồn dữ liệu, nội suy, BLH, đỉnh tháng 9 | Thêm mục mô tả dữ liệu |
| 2 | Đánh giá lại với gốc trượt 1h | Làm lại Bảng 4.1–4.3, Hình 4.1, 4.4 |
| 3 | Sửa STL, chạy đủ DM và Granger | Sửa các kết luận ở B2, B3, B6 |
| 4 | Ablation BLH và nhánh MLP, thêm 1–2 baseline | Thêm bảng cấu hình |
| 5 | Tính Precision, Recall, độ phủ | Viết mở đầu, tóm tắt, hạn chế |

Bước 1 phải làm trước, vì nếu có rò rỉ do nội suy thì mọi kết quả phải chạy lại. Nếu quá gấp, hãy giữ kết quả cũ nhưng **ghi rõ h trùng với giờ trong ngày** và bỏ các kết luận theo chân trời.

### Nếu còn thời gian

1. Past-only so với dự báo thời tiết có sẵn tại thời điểm t (dùng bản dự báo lưu trữ, không dùng thực đo tương lai).
2. Kiểm chứng trên dữ liệu trạm đo mặt đất.
3. Walk-forward, huấn luyện lại định kỳ.
4. Conformal prediction cho khoảng dự báo.
5. Ensemble PatchTST và LightGBM (chọn trọng số trên Val), sau đó thử Chronos-2.

## Câu nên chuẩn bị trước khi bảo vệ

- Dữ liệu này đo ở đâu?
- Vì sao h = 12 tốt hơn h = 1?
- BLH thiếu 6 tháng thì xử lý thế nào?
