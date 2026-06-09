# PROGRESS.md - Theo dõi tiến độ hằng ngày

## Thông tin dự án
- **Đề tài:** Research and Application of Time-Series Foundation Models in Multivariate Server Load Forecasting
- **Dataset:** Zanbil.ir Web Server Access Logs
- **Tuần hiện tại:** Week 5
- **Phase hiện tại:** Phase 5 - Deployment (REST API + Docker) — *Phase 4 đã khóa.*
- **Cập nhật lần cuối:** 2026-04-18

## To-do
- [ ] Mở rộng ablation: sweep lookback `L=96/192/288` cho iTransformer.

## In-Progress
- [ ] Triển khai Phase 5: REST API + Docker (theo roadmap sau khi khóa Phase 4).

## Done
- [x] Hoàn thành notebook pipeline dữ liệu (Done on 2026-04-15)
  - **Output:** Regex parser 7 trường, chunking 1,000,000 dòng, clean + timezone UTC + `is_bot`.
  - **Evidence (file/figure/table):** `notebooks/01_data_pipeline_and_eda.ipynb`
- [x] Hoàn thành xuất dữ liệu sạch parquet (Done on 2026-04-15)
  - **Output:** Tệp dữ liệu sạch v1 phục vụ EDA/benchmark.
  - **Evidence (file/figure/table):** `data/processed/clean_log_v1.parquet`
- [x] Hoàn thành báo cáo Data Quality v1 (Done on 2026-04-15)
  - **Output:** Thống kê đầy đủ 8 mục yêu cầu.
  - **Evidence (file/figure/table):** `reports/01_data_quality_v1.md`
- [x] Hoàn thành Full Data Pipeline và báo cáo chất lượng full data (Done on 2026-04-15)
  - **Output:** Chạy clean toàn bộ 10,365,152 dòng, loại bot bằng regex, lưu parquet full và báo cáo tổng hợp.
  - **Evidence (file/figure/table):** `data/processed/clean_log_full.parquet`, `reports/01b_full_data_quality.md`, `src/data/make_dataset.py`
- [x] Hoàn thành Deep EDA trên Full Data và chốt checkpoint kỹ thuật M1 (Done on 2026-04-16)
  - **Output:** Gắn nhãn static/dynamic, chọn Top 5 series động, resample 15 phút, tính sparsity + ACF lag 96, trực quan hóa time-series.
  - **Evidence (file/figure/table):** `notebooks/02_deep_eda_and_strategy.ipynb`, `reports/02_strategy_metrics.json`, `reports/figures/02_top5_total_requests_15T.png`, `reports/02_strategy_checkpoint.md`
- [x] Ký duyệt Milestone M1 Signed-off (Done on 2026-04-16)
  - **Output:** Chốt chiến lược forecasting đa biến đa chuỗi cho Phase 2/3.
  - **Evidence (file/figure/table):** `reports/02_strategy_checkpoint.md`
- [x] Hoàn thành Nhịp 3a - Feature Engineering, Split và Naive Baselines (Done on 2026-04-16)
  - **Output:** Tạo panel 15T top5, sinh feature tabular chống leakage, split 70/15/15 theo thời gian, benchmark Naive-1 và Naive-96.
  - **Evidence (file/figure/table):** `notebooks/03_baseline_protocol_and_features.ipynb`, `src/experiments/phase2_3a_core.py`, `src/experiments/run_phase2_3a.py`, `data/processed/top5_15min_panel.parquet`, `data/processed/train_tabular.parquet`, `data/processed/val_tabular.parquet`, `data/processed/test_tabular.parquet`, `reports/03a_naive_baselines_and_features.md`
- [x] Hoàn thành Nhịp 3b - XGBoost Baseline (One-step h=1) và khóa Phase 2 (Done on 2026-04-16)
  - **Output:** Huấn luyện 3 global XGBoost models với early stopping, so sánh leaderboard với Naive-1/Naive-96, lưu model artifacts.
  - **Evidence (file/figure/table):** `notebooks/03b_xgboost_baseline.ipynb`, `src/models/train_xgb.py`, `models/baseline/xgb_total_requests.joblib`, `models/baseline/xgb_total_bytes_mb.joblib`, `models/baseline/xgb_error_rate.joblib`, `reports/03b_xgboost_baseline.md`, `reports/03b_leaderboard.csv`
- [x] Hoàn thành Phase 3 - iTransformer với NeuralForecast (Done on 2026-04-16)
  - **Output:** Chuẩn hóa panel sang long format 15 `unique_id`, huấn luyện `iTransformer (h=1, input_size=192, n_series=15)`, rolling forecast toàn bộ test horizon, cập nhật leaderboard 4 mô hình.
  - **Evidence (file/figure/table):** `notebooks/04_itransformer_implementation.ipynb`, `src/models/tsfm/train_itransformer.py`, `data/processed/top5_long_15uid.parquet`, `models/sota/itransformer_nf`, `reports/04_itransformer_predictions.csv`, `reports/04_itransformer_detail.csv`, `reports/04_itransformer_results.md`, `reports/04_itransformer_run_summary.json`, `reports/03b_leaderboard.csv`
- [x] Hoàn thành lõi Phase 4 - Multi-step Ablation `h=8` (Done on 2026-04-17)
  - **Output:** Tạo pipeline `h=8` cho Naive-1/Naive-96, XGBoost Direct Multi-output, iTransformer `local_safe`; xuất leaderboard + phân tích degradation `h=1 -> h=8` và profile compute-aware.
  - **Evidence (file/figure/table):** `notebooks/05_multi_step_ablation.ipynb`, `src/experiments/run_ablation_h8.py`, `reports/05_ablation_h8_leaderboard.csv`, `reports/05_ablation_h8_detail.csv`, `reports/05_h8_degradation_vs_h1.csv`, `reports/05_itransformer_profile_compare.csv`, `reports/05_ablation_h8_results.md`, `reports/05_ablation_run_summary.json`
- [x] Chạy Kaggle H100 `h100_boosted` và ghép so sánh Local vs H100 vào báo cáo (Done on 2026-04-18)
  - **Output:** Export `reports/05_ablation_h8_results_h100.md`; cập nhật `reports/05_ablation_h8_results.md` với bảng delta iTransformer/XGBoost và nhận định compute-aware.
  - **Evidence (file/figure/table):** `reports/05_ablation_h8_results_h100.md`, `reports/05_ablation_h8_results.md`
- [x] Error Taxonomy — biểu đồ h=8 (`total_requests`) + báo cáo hình ảnh (Done on 2026-04-18)
  - **Output:** Notebook 05b, module vẽ figure tái sử dụng `run_ablation_h8`, 3 PNG (degradation / peak zoom / error-by-hour), Markdown báo cáo; cache parquet CV iTransformer tại `reports/cache/` để chạy lại nhanh.
  - **Evidence (file/figure/table):** `notebooks/05b_error_taxonomy_viz.ipynb`, `src/experiments/plot_05b_error_taxonomy.py`, `reports/05b_error_taxonomy_report.md`, `reports/figures/05b_degradation_total_requests_mae.png`, `reports/figures/05b_peak_zoom_total_requests_h8.png`, `reports/figures/05b_abs_error_by_hour_h8.png`
- [x] **Khóa Phase 4** — Ablation `h=8` + Error Analysis (taxonomy) hoàn tất (Done on 2026-04-18)

## Blockers / Issues
- **Issue 1: Thiếu engine parquet khi chạy lần đầu**
  - **Impact:** Không thể export parquet.
  - **Owner:** Nhóm Data
  - **Mitigation:** Cài `pyarrow` và chạy lại pipeline.
  - **Status:** Closed

## Decisions Log
- **2026-04-15: Dùng chunking 100,000 và giới hạn 1,000,000 dòng cho phase 1**
  - **Context:** File log 3.3GB có rủi ro OOM.
  - **Alternatives considered:** Đọc full file; chunking nhỏ hơn 50k.
  - **Why selected:** Cân bằng tốc độ và ổn định bộ nhớ trong buổi đầu.
- **2026-04-15: Chuẩn hóa thời gian về UTC bằng cách trừ 3 giờ 30 phút**
  - **Context:** Log gốc có offset `+0330`.
  - **Alternatives considered:** Giữ nguyên timezone local.
  - **Why selected:** Đồng bộ chuẩn thời gian cho pipeline forecasting nhiều nguồn.
- **2026-04-15: Chạy full data theo script riêng và loại bot trước EDA**
  - **Context:** Cần tập clean full để Deep EDA phản ánh tải người dùng thật cho bài toán autoscaling.
  - **Alternatives considered:** Tiếp tục giới hạn 1M dòng; giữ bot trong tập full.
  - **Why selected:** Tối ưu tính đại diện dữ liệu full + giảm nhiễu traffic tự động.
- **2026-04-16: Chốt hướng Deep EDA với lọc static + resample 15 phút**
  - **Context:** Top endpoint ban đầu bị chi phối bởi static assets, cần tập trung tải backend động.
  - **Alternatives considered:** Giữ toàn bộ traffic; chuyển hẳn sang khung 1h.
  - **Why selected:** Dynamic-only + 15 phút giữ được seasonality (ACF lag 96 cao ở phần lớn series) và đủ chi tiết cho autoscaling.
- **2026-04-16: Khóa protocol chống leakage cho Nhịp 3a**
  - **Context:** Feature tabular cho XGBoost dễ rò rỉ dữ liệu nếu tính sai rolling/cross-target.
  - **Alternatives considered:** Tính rolling trực tiếp trên target tại t; dùng cross-target không shift.
  - **Why selected:** Rolling trên `target.shift(1)` và `bytes_per_request_lag1` giúp đảm bảo chỉ dùng quá khứ.
- **2026-04-16: Notebook và script chạy độc lập**
  - **Context:** Cần tách nơi chạy (Kaggle notebook vs local script) để ổn định vận hành nhiều môi trường.
  - **Alternatives considered:** Notebook import trực tiếp core từ script.
  - **Why selected:** Hai luồng độc lập tránh phụ thuộc môi trường và giảm lỗi triển khai.
- **2026-04-16: Chốt baseline one-step cho XGBoost**
  - **Context:** Tech Lead yêu cầu tránh over-engineering ở baseline phase.
  - **Alternatives considered:** Recursive multi-step ngay từ baseline.
  - **Why selected:** One-step h=1 đơn giản, dễ kiểm chứng, giữ fairness cho so sánh với TSFM ở Phase 3.
- **2026-04-16: Dùng long format 15 `unique_id` cho iTransformer**
  - **Context:** `NeuralForecast` yêu cầu chuẩn `unique_id`, `ds`, `y`, trong khi bài toán có 5 series và 3 targets.
  - **Alternatives considered:** Giữ wide panel; gom toàn bộ target vào 1 series duy nhất.
  - **Why selected:** Tách thành 15 `unique_id` giúp giữ đúng cấu trúc multivariate multi-series và tận dụng attention chéo giữa các chuỗi/target.
- **2026-04-16: Chọn `NeuralForecast` thay vì tự code PyTorch iTransformer**
  - **Context:** Cần giảm rủi ro bug khi triển khai TSFM trong thời gian ngắn.
  - **Alternatives considered:** Tự viết dataloader/model PyTorch; fork repo gốc.
  - **Why selected:** `NeuralForecast` có sẵn `iTransformer`, hỗ trợ pipeline huấn luyện/dự báo ổn định hơn và phù hợp notebook Kaggle + script local.
- **2026-04-17: Chốt chiến lược Direct Multi-output cho XGBoost ở `h=8`**
  - **Context:** Recursive multi-step dễ tích lũy lỗi và khó debug trong giai đoạn ablation.
  - **Alternatives considered:** Recursive one-model; train 8 model tách biệt theo từng bước.
  - **Why selected:** `MultiOutputRegressor(XGBRegressor)` cho phép dự báo trực tiếp vector 8 bước, ổn định và minh bạch khi so sánh degradation.
- **2026-04-17: Dùng 2 profile iTransformer (local-safe vs h100_boosted)**
  - **Context:** Cần tách tác động kiến trúc và tác động compute budget trong kết luận học thuật.
  - **Alternatives considered:** Chỉ chạy một cấu hình duy nhất.
  - **Why selected:** Hai profile giúp lượng hóa rõ độ nhạy TSFM theo tài nguyên tính toán, phù hợp thực tế triển khai trên Kaggle H100.
- **2026-04-18: Ghép báo cáo Local vs Kaggle H100 trong `05_ablation_h8_results.md`**
  - **Context:** Cần một nơi tổng hợp cho hội đồng, tránh phải đọc hai file rời.
  - **Alternatives considered:** Chỉ giữ file H100 riêng.
  - **Why selected:** Báo cáo chính giữ leaderboard local + bảng delta + link file H100 đầy đủ.
- **2026-04-18: Error taxonomy qua module `plot_05b_error_taxonomy.py` + cache CV**
  - **Context:** Notebook cần chạy lại ổn định; huấn luyện iTransformer mỗi lần mở notebook quá chậm trên CPU.
  - **Alternatives considered:** Chỉ notebook nhân đôi toàn bộ code; không cache.
  - **Why selected:** Một module import được từ notebook + lưu `reports/cache/05b_itransformer_cv_<profile>.parquet` sau lần chạy đầu giúp tái sinh PNG nhanh (vẫn huấn luyện lại XGBoost mỗi lần — chi phí chấp nhận được).
- **2026-04-18: Sửa degradation CSV + plot (gom trùng khóa, leaderboard horizon_mean đúng tầng)**
  - **Context:** `05_ablation_h8_detail.csv` từng có nhiều dòng trùng `(model, target, horizon_step)`; line plot nối MAE lệch tạo spike giả; `aggregate_horizon_mean` gom thiếu `horizon_step` làm leaderboard sai khi có trùng.
  - **Alternatives considered:** Chỉ sửa plot, không đụng pipeline.
  - **Why selected:** Gom ở nguồn + hai bước mean (theo bước → theo target) đảm bảo CSV, leaderboard, degradation markdown và figure 05b thống nhất.

## Metrics Snapshot (Weekly)
- **Baseline best MAE (`h=8`, local):** `XGBoost` tốt nhất ở `error_rate≈0.0321`; `Naive-1` tốt nhất ở `total_requests≈975.34` và `total_bytes_mb≈8.32`.
- **TSFM / iTransformer (`h=8`, H100 boosted):** MAE `error_rate≈0.03211` (nhỉnh hơn XGBoost), `total_requests≈2076.81`, `total_bytes_mb≈13.86`; RMSE `error_rate≈0.0617` thấp hơn rõ XGBoost trên cùng export Kaggle.
- **So với local_safe:** iTransformer giảm MAE trên cả 3 target khi chạy H100 (`error_rate` −0.0015, `bytes` −0.32, `requests` −42.2).
- **Ghi chú drift/error pattern:** Trên H100, degradation_ratio của iTransformer ở `total_requests` (~1.59) và `total_bytes_mb` (~1.43) tốt hơn XGBoost (~1.74 / ~1.85); `Naive-1` vẫn thắng tuyệt đối MAE trên `requests`/`bytes` nhưng kém hơn ở `error_rate` so với XGBoost/iTransformer.

## Kế hoạch 3 ngày tới
- **Day 1:** Khởi tạo Phase 5 — skeleton REST API + Dockerfile (theo đề cương triển khai).
- **Day 2:** (Tuỳ chọn) sweep lookback `L` cho iTransformer trên H100 / local.
- **Day 3:** Kiểm thử end-to-end dự báo qua API và cập nhật tài liệu vận hành.

---

## Quy tắc cập nhật
- Cập nhật cuối mỗi phiên làm việc trong ngày.
- Mọi thay đổi quyết định kỹ thuật bắt buộc ghi vào `Decisions Log`.
- Blocker mở quá 24h phải có phương án giảm thiểu.
