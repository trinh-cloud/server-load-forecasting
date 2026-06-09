# PLAN.md - Kế hoạch thực thi theo tuần

## Đề tài
- **Research and Application of Time-Series Foundation Models in Multivariate Server Load Forecasting**
- **Dataset chính:** Zanbil.ir Web Server Access Logs
- **Chiến lược:** Data-Driven Decision (chốt mô hình sau checkpoint EDA + tiền xử lý)

## Tuần 1 - Phase 1: Deep EDA, Data Pipeline (phần 1)
- [ ] Xác nhận mục tiêu dự báo và use-case vận hành (capacity planning/autoscaling). (`[Điểm Problem]`, `[Điểm Show]`)
- [ ] Parse log thành bảng sự kiện chuẩn (`timestamp`, `method`, `path`, `status`, `bytes`, `ua`, `referrer`). (`[Điểm Data]`, `[Điểm Show]`)
- [ ] Xây pipeline làm sạch v1: lỗi parse, timezone, deduplicate. (`[Điểm Data]`, `[Điểm Show]`)
- [ ] Data quality report v1: missing, outlier, status distribution, top endpoint, bot ratio. (`[Điểm Data]`, `[Điểm Result]`)

## Tuần 2 - Phase 1: Deep EDA, Strategy Checkpoint (phần 2)
- [ ] EDA chuyên sâu: seasonality, trend, drift, burst/spike, correlation. (`[Điểm Data]`, `[Điểm Experiment]`, `[Điểm Result]`)
- [ ] Đánh giá resampling (5m/15m/1h), chọn granularity tối ưu. (`[Điểm Data]`, `[Điểm Experiment]`)
- [ ] Thiết kế feature taxonomy theo dữ liệu thực tế (temporal/lag/rolling/context). (`[Điểm Method]`, `[Điểm Experiment]`)
- [ ] **Checkpoint bắt buộc:** chốt target, resample, chiến lược forecasting (multi-series hay global), shortlist baseline + TSFM. (`[Điểm Method]`, `[Điểm Experiment]`, `[Điểm Show]`)

## Tuần 3 - Phase 2: Baseline Implementation & Protocol Setup
- [ ] Cố định protocol chống leakage (time split train/val/test). (`[Điểm Experiment]`, `[Điểm Result]`)
- [ ] Chốt metric chuẩn: MAE, RMSE, sMAPE (+ MASE nếu cần). (`[Điểm Result]`, `[Điểm Experiment]`)
- [ ] Huấn luyện baseline truyền thống (ARIMA/SARIMA, XGBoost, naive). (`[Điểm Method]`)
- [ ] Chuẩn hóa benchmark runner để so sánh công bằng. (`[Điểm Method]`, `[Điểm Show]`)

## Tuần 4 - Phase 3: SOTA/TSFM Implementation & Fine-tuning
- [ ] Tích hợp TSFM đã chọn (ưu tiên iTransformer; cân nhắc TimesFM). (`[Điểm Method]`)
- [ ] Tối ưu sequence length, feature alignment, series_id pipeline. (`[Điểm Method]`, `[Điểm Experiment]`)
- [ ] Huấn luyện/validation theo protocol tuần 3 và tạo bảng so sánh Baseline vs TSFM. (`[Điểm Method]`, `[Điểm Result]`)

## Tuần 5 - Phase 4: Ablation Study & Error Analysis
- [ ] Chạy ablation bắt buộc: feature/lookback/horizon/module. (`[Điểm Experiment]`, `[Điểm Method]`)
- [ ] Xây failure taxonomy và error analysis theo lát cắt endpoint/thời gian/status. (`[Điểm Result]`, `[Điểm Data]`)
- [ ] Chốt kết luận kỹ thuật: mô hình thắng theo ngữ cảnh nào và lý do. (`[Điểm Result]`, `[Điểm Method]`)

## Tuần 6 - Phase 5: Deployment, Demo, Final Report
- [ ] Triển khai REST API (FastAPI): `/predict`, `/health`, `/metadata`. (`[Điểm Show]`, `[Bonus]`)
- [ ] Dockerize hệ thống (`Dockerfile`, `docker-compose`, reproducible env). (`[Điểm Show]`, `[Bonus]`)
- [ ] Hoàn thiện báo cáo khoa học + slide bảo vệ + kịch bản demo. (`[Điểm Show]`, `[Điểm Result]`, `[Bonus]`)

## Milestones
- **M1 (cuối tuần 2):** Strategy Checkpoint signed-off
- **M2 (cuối tuần 3):** Baseline benchmark hoàn chỉnh
- **M3 (cuối tuần 4):** TSFM benchmark hoàn chỉnh
- **M4 (cuối tuần 5):** Ablation + Error Analysis hoàn chỉnh
- **M5 (cuối tuần 6):** API Docker demo + báo cáo final ready
