# SLIDE_PLAN.md

## Thông tin chung

- **Đề tài:** _Nghiên cứu và Ứng dụng Time-Series Foundation Models cho Dự báo Tải Đa biến trên Server_

## Bìa

- **Tiêu đề lớn:** _Research and Application of Time-Series Foundation Models in Multivariate Server Load Forecasting_
- **Môn học:** Deep Learning
- **Giảng viên hướng dẫn:** TS. Nguyễn Xuân Đức
- **Nhóm SV 01:**
  - Trần Đức Trình - B22DCKH122
  - Nguyễn Ngọc Quang - B22DCKH092

---

## Slide 1 – Đặt vấn đề & Phạm vi nghiên cứu

- **Bài toán thực tế:** Autoscaling cho cloud/web server – tự động điều chỉnh tài nguyên dựa trên tải (traffic) thực tế, thay vì cấp phát cố định kém tối ưu.
- **Hạn chế phương pháp truyền thống (Reactive Autoscaling):** Thường chỉ phản ứng khi sự kiện đã xảy ra, dẫn tới việc scaling bị trễ hoặc không hiệu quả.
- **Giải pháp đề xuất:** Dùng dự báo đa biến ngắn hạn, tận dụng mô hình TSFM để dự đoán các chỉ số tải trong tương lai, giúp chủ động scaling.
- **Phạm vi nghiên cứu:**
  - Dữ liệu thực tế log truy cập từ web server (5 nhóm endpoint có lượng traffic lớn nhất)
  - 3 chỉ số tải dự báo: tổng số request (`total_requests`), dung lượng truyền tải (`total_bytes_mb`), tỷ lệ lỗi (`error_rate`)

---

## Slide 2 – Động lực & Thách thức

- **Tính chất "burst":** Lưu lượng traffic không tăng đều mà xuất hiện các spike bất thường, gây khó dự báo.
- **Tính đa biến & tác động lẫn nhau:** Các nhóm API, hình ảnh, backend... có thể ảnh hưởng qua lại dẫn đến biến động đồng thời lỗi/tải.
- **Thách thức thực tế:** Đối phó với hiệu ứng "gai" (spike), yêu cầu phản ứng nhanh, vẫn đảm bảo độ chính xác dự báo cho autoscaling.

---

## Slide 3 – Dữ liệu (Dataset)

- **Nguồn dữ liệu gốc:** Zanbil.ir Web Server Access Logs (Kaggle: https://www.kaggle.com/datasets/eliasdabbas/web-server-access-logs)
- **Mô tả:** Dữ liệu truy cập thực tế một e-commerce lớn với hơn 10 triệu dòng log (10,365,152 dòng)
- **Cấu trúc log ví dụ:**
  ```
  10.10.10.10 - - [18/Apr/2026:10:00:00 +0000] "GET /api/v1/users HTTP/1.1" 200 1234 "https://www.zanbil.ir/" "Mozilla/5.0 (...)"
  ```
- **Các trường rút trích:**
  - `timestamp`, `method`, `path`, `status`, `bytes`, `user_agent`
- **Tiền xử lý:** Chuyển log sang bảng cấu trúc để aggregate từng chỉ số thành dạng time-series, loại bỏ các dòng log lỗi parse.

---

## Slide 4 – Tiền xử lý và Data Pipeline

- **Nhóm URL (Endpoint Grouping):** Gom hàng nghìn URL chi tiết thành nhóm chức năng lõi (vd: các endpoint /api/v1/users, /api/v1/products được gom thành nhóm `api`)
- **Tổng hợp thời gian (Time Aggregation):** Lấy mẫu ở mức 15 phút thay vì theo từng request (làm mịn dữ liệu, giảm nhiễu và giữ đủ độ chi tiết để phản ứng nhanh)
- **Mục tiêu pipeline:** Biến dữ liệu log thô sang chuỗi thời gian đồng nhất, phục vụ chuẩn bị mô hình học

---

## Slide 5 – Phân tích dữ liệu khám phá (EDA)

- **Loại bỏ traffic bot (~10%):** Đảm bảo server chỉ phục vụ request người dùng thực, tránh nhiễu "ảo"
- **Lọc API động/thụ động:** Chỉ giữ lại API dynamic (dynamic API), nhóm image chiếm Top 1 tải động (gây tải CPU xử lý realtime)
- **Phân tích chu kỳ và thưa thớt:**
  - Một số nhóm endpoint có tính chu kỳ mạnh (ACF cao, vd: API m & settings với lag 96 = 24h đạt ~0.90)
  - Nhóm thưa thớt, nhiều gai nhiễu (vd: API rapidgrails, sparsity 40%, ACF thấp 0.21) rất khó dự báo.

---

## Slide 6 – Baseline: XGBoost

- **XGBoost**: Mô hình cây quyết định tăng cường mạnh mẽ, phổ biến cho dự báo chuỗi thời gian.
- **Triển khai truyền thống:** Do XGBoost không hỗ trợ multivariate forecasting, thông thường phải huấn luyện 15 mô hình riêng lẻ cho mỗi nhóm chỉ/mỗi target (local model).
- **Cách tiếp cận mới:** Xây dựng một mô hình global dùng chung cho nhiều target (global-per-target, cross-learning), cho phép các API có ít dữ liệu "học ké" quy luật thời gian từ nhóm nhiều dữ liệu - giúp giảm overfitting cho vùng thưa thớt.
- **Tham khảo:** Ý tưởng từ giải pháp thắng giải Makridakis 5 (M5) Kaggle về xây dựng global model cho time-series. [Bổ sung link nếu cần]

---

## Slide 7 – Kết quả Baseline XGBoost (h=1)

_Bảng so sánh các mô hình dự báo tại bước dự báo ngắn h=1:_

| Model    | Target         | MAE | RMSE |
| -------- | -------------- | --- | ---- |
| Naive-1  | error_rate     | x   | x    |
| Naive-96 | error_rate     | x   | x    |
| XGBoost  | error_rate     | x   | x    |
| Naive-1  | total_bytes_mb | x   | x    |
| Naive-96 | total_bytes_mb | x   | x    |
| XGBoost  | total_bytes_mb | x   | x    |
| Naive-1  | total_requests | x   | x    |
| Naive-96 | total_requests | x   | x    |
| XGBoost  | total_requests | x   | x    |

---

## Slide 8 – Kiến trúc iTransformer (SOTA 2024)

- **Vấn đề của Transformer truyền thống:** Mỗi time-step là một token → khó nắm bắt bối cảnh thời gian toàn cục, tính toán phức tạp O(N²).
- **Đổi mới (iTransformer):** Mỗi biến (series) thành một token duy nhất (Series-as-Token), toàn bộ chuỗi lịch sử là một vector – giúp attention học tập trung hoàn toàn tương quan giữa các biến (cross-variate correlations), giảm độ trễ tính toán.
- **Nguồn:** Bài báo “iTransformer: Inverted Transformers Are Effective for Time Series Forecasting” (Tsinghua University, ICLR 2024).
- **Hình minh hoạt:** So sánh Vanilla vs Inverted Transformer (dán hình ống trụ dọc-ngang từ bài báo).

---

## Slide 9 – Thiết lập thực nghiệm iTransformer

- **Đầu vào:** 15 chuỗi thời gian song song (5 nhóm API × 3 chỉ số target)
- **Cửa sổ trượt:** Nhìn lại 192 bước (tương đương 48h) giúp nắm chu kỳ ngày/đêm đầy đủ.
- **Cơ chế học:**
  - _Series-as-Token:_ Coi toàn bộ lịch sử của một biến là một token đầu vào
  - _Cross-Series Attention:_ Attention học mối quan hệ giữa các API (vd: image tăng thì error_rate biến động thế nào...)
- **Tham khảo chi tiết:** Tài liệu hướng dẫn sử dụng/triển khai SOTA iTransformer [đính kèm link]

---

## Slide 10 – Kết quả Thực nghiệm (Leaderboard h=8)

- **Bài test sinh tử cho Auto-scaling:** Dự báo xa 2 tiếng ($h=8$) để có đủ vùng đệm thời gian khởi động server.

- **Bảng Xếp hạng (Leaderboard):**
  - **Naive-1:** Thất bại ở tầm nhìn xa, bộc lộ rõ điểm yếu "lệch pha" (Phase Shift).
  - **XGBoost:** Ổn định toàn diện, duy trì MAE/RMSE ở mức an toàn.
  - **iTransformer:** Vượt trội ở các chỉ số lỗi hệ thống (`error_rate`) nhờ khả năng nhìn xa của mạng Inverted Attention.

- **Kết luận:** Mô hình DL bắt đầu thể hiện giá trị sinh tồn khi yêu cầu Horizon dự báo kéo dài.

---

## Slide 11 – Thực nghiệm Cắt bỏ (Univariate Ablation)

- **Mục tiêu thực nghiệm:** Kiểm chứng xem cơ chế "Học đa biến" (Cross-learning) của iTransformer có thực sự mang lại lợi ích cho _tất cả_ các API hay không.

- **Kết quả Bóc tách (Multivariate vs. Univariate):**
  - `error_rate`: Đa biến **giảm 4.0%** sai số. 🟢
  - `total_requests`: Đa biến **giảm 2.1%** sai số. 🟢
  - `total_bytes_mb`: Đa biến **TĂNG 7.9%** sai số (Đơn biến tốt hơn). 🔴

- **Phát hiện học thuật (Insight):**
  - Tải Request và Lỗi hệ thống có tương quan vật lý mạnh (Tải cao sinh ra nhiều lỗi) $\rightarrow$ Học chéo rất hiệu quả.
  - Băng thông (Bytes) phụ thuộc vào dung lượng file độc lập $\rightarrow$ Ép học chéo gây ra **Hiệu ứng nhiễu (Noise Effect)**.

- **Đề xuất Kiến trúc lai (Hybrid Architecture):** Dùng Đa biến cho Request/Error, và Đơn biến cho Băng thông.

---

## Slide 12 – Error Analysis: Hiện tượng Lệch pha & Suy thoái

- **Phân tích Lỗi Lệch pha (Phase Shift):**
  - Ở tầm nhìn $h=8$, mô hình quán tính (Naive-1) luôn dự báo đỉnh tải chậm hơn thực tế 1 nhịp.
  - Hậu quả trong Auto-scaling: Server bị sập do "Under-provisioning" trước khi được cấp phát.

- **Đường cong Suy thoái (Degradation Curve):**
  - Đánh giá sự tăng trưởng của sai số (MAE) khi Horizon tăng từ $h=1$ lên $h=8$.
  - XGBoost và iTransformer có độ dốc suy thoái thấp, chứng minh tính bền bỉ (Robustness) của mô hình.

---

## Slide 13 – Error Analysis: Sự cố Flatline & Post-mortem

- **Hiện tượng "Chết lâm sàng" (Flatline):** Mô hình iTransformer dự báo tải bằng 0 liên tục trên API thưa thớt (`rapidgrails`).

- **Phân tích nguyên nhân (Post-mortem):**
  - Dữ liệu quá thưa thớt (Sparsity ~40%) kết hợp với cấu hình chuẩn hóa (Scaler) không phù hợp làm triệt tiêu Gradient.

- **Bài học MLOps:** Sự cần thiết của cơ chế Fallback. Khi mô hình trả về 0 liên tục, hệ thống giám sát phải tự động chuyển về Rule-based (Naive) để giữ an toàn cho server.

---

## Slide 14 – MLOps & Đảm bảo Triển khai

- **Endpoint chính phục vụ autoscaling:** `/predict/autoscaling` – định nghĩa rõ ràng input/output, checking loại dữ liệu và tính an toàn.
- **Triển khai hệ thống qua Docker:** Cho phép đóng gói, dễ dàng sử dụng fallback mock output khi model chưa sẵn sàng.
- **Document đầy đủ:** Hướng dẫn tái lập chạy/thử nghiệm/deploy, sơ đồ pipeline, luồng vận hành CI/CD.
- **Hình minh họa:** `main.py`, `Dockerfile`, sơ đồ sequence/pipeline (nếu có).

---

## Slide 15 – Tổng kết & Định hướng

- **Hạn chế:** Liệt kê những điểm chưa triệt để của phương pháp, dữ liệu, mô hình.
- **Định hướng tương lai:** Mở rộng hệ benchmark, khai thác thêm foundation model, áp dụng trên các hệ server thực tế lớn hơn, cải thiện robust/real-time.
