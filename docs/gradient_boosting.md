# Gradient Boosting Regressor — Bước 6D.1–6D.2

## Phạm vi hiện tại

`src/gradient_boosting_model.py` cung cấp factory Pipeline, kiểm tra đầu vào, hàm fit, predict kèm diagnostics và evaluate. Bước 6D.1 kiểm thử API bằng fixture synthetic; Bước 6D.2 đã chạy thí nghiệm ban đầu với cờ tường minh `--run-experiment`. Entrypoint mặc định vẫn chỉ khởi tạo Pipeline chưa fit. Kết quả train/validation và giới hạn được ghi ở phần 6D.2 bên dưới. Chưa đánh giá test, tuning, cross-validation hoặc nghiệm thu học thuật.

Schema test là 11 đặc trưng gốc theo thứ tự đã quản lý trong `src.data_splitting.FEATURE_ORDER`. Feature Engineer và tree `ColumnTransformer` hiện có tạo các đặc trưng ứng viên, One-Hot các biến categorical và passthrough biến numeric/binary. Không thêm hoặc loại đặc trưng ở module này. Nhóm cần xác nhận riêng schema nghiên cứu trước Bước 6D.2; quyết định dùng schema ở các model trước không tự động phê duyệt cho Gradient Boosting.

## Thuật toán và cấu hình

Gradient Boosting xây dựng tuần tự các cây hồi quy nhỏ; mỗi bước bổ sung cây để giảm loss của ensemble hiện tại. Cấu hình ban đầu dùng `loss="squared_error"`, `learning_rate=0.1`, `n_estimators=100`, `subsample=1.0`, `max_depth=3`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=None`, `random_state=42` và `n_iter_no_change=None`. Không dùng early stopping nội bộ hoặc `n_jobs`; cấu hình này chưa được chạy trên dữ liệu nghiên cứu.

Trong scikit-learn 1.9.1, chữ ký vẫn hiển thị `criterion`, nhưng tài liệu estimator đánh dấu tham số deprecated từ 1.9, nói rõ nó không còn tác dụng và sẽ bị bỏ ở 1.11. Truyền `criterion="friedman_mse"` trong kiểm tra cục bộ phát `FutureWarning`; vì vậy factory bỏ qua đối số này và dùng default hiện hành. Tài liệu phiên bản ghi default lịch sử là `friedman_mse`. Đây là lựa chọn tương thích nhằm giữ hành vi mặc định, không thay đổi các tham số khác. Factory từ chối override `criterion` để tránh cảnh báo bị bỏ qua.

`GradientBoostingRegressor` của phiên bản cài đặt nhận CSR sparse từ tree preprocessing; fit/predict đã được xác minh bằng fixture nhỏ. Không chuyển ma trận sang dense trong module. Số cột mã hóa tùy categories có mặt trong dữ liệu fit; không hard-code 116 cho fixture.

## API

- `build_gradient_boosting_pipeline(*, estimator_params=None)`: tạo Pipeline mới, chưa fit, clone được. Tham số override dành cho test nhỏ; mặc định cấu hình không đổi.
- `validate_gradient_boosting_inputs(X, y=None)`: gọi validator model-independent hiện có để xác minh thứ tự/schema 11 cột, cột leakage, giá trị số hữu hạn, target không âm và alignment; không sửa dữ liệu.
- `fit_gradient_boosting(X_train, y_train, *, estimator_params=None)`: validate, tạo Pipeline mới và chỉ fit dữ liệu caller đưa vào. Caller chịu trách nhiệm truyền train; hàm không tải hay chia dataset.
- `predict_gradient_boosting_with_diagnostics(pipeline, X)`: yêu cầu Pipeline đã fit, chỉ gọi `predict`, giữ index, lưu prediction raw và áp dụng `max(0, raw)` cho bản clipped. Diagnostics gồm số mẫu, số/tỷ lệ prediction âm, min/max/mean raw/clipped và số giá trị bị đổi.
- `evaluate_gradient_boosting(y_true, raw_prediction, clipped_prediction, *, split)`: chỉ nhận `train` hoặc `validation`; kiểm tra alignment, hữu hạn, target không âm và clipping nhất quán. Dùng lại `src.metrics` để trả MAE, RMSE, R² riêng cho raw và clipped. MAE là metric chính theo thiết kế hiện tại, chưa thay cho diễn giải của nhóm.

R² không xác định được giữ theo contract metrics hiện có (`r2=None` kèm trạng thái). Prediction không bị làm tròn; module không fit trong predict/evaluate và không cho phép split test.

## Kiểm thử và tái lập

Các kiểm thử dùng dữ liệu synthetic, bao gồm factory/clone, sparse preprocessing, fit độc lập, categories học theo phần fit, schema/leakage/target validation, index, prediction/clipping/diagnostics, metrics và chặn test split. Đây là kiểm tra hành vi API, không phải bằng chứng hiệu năng.

Lệnh kiểm tra module:

```powershell
.\.venv\Scripts\python.exe -m src.gradient_boosting_model
.\.venv\Scripts\python.exe -m pytest tests/test_gradient_boosting_model.py -v --basetemp=.pytest_tmp_codex -p no:cacheprovider
```

## Nội dung nhóm cần tự kiểm chứng và hoàn thiện

- Nhóm đã xác nhận schema 20 đặc trưng và chính sách clipped prediction riêng cho thí nghiệm ban đầu; xác nhận này không phải lựa chọn đặc trưng cuối cùng.
- Đọc, kiểm chứng và có thể giải thích Pipeline, loss, learning rate, số estimators, tree depth, clipping và metrics.
- Tự phân tích kết quả nghiên cứu sau khi có thí nghiệm; không dùng module synthetic để đưa ra kết luận mô hình.
- Giữ các giới hạn của Random Forest ở trạng thái hiện tại; Bước 6D.1 không thay đổi handoff hoặc các quyết định pending đó.

## Bước 6D.2 — Thí nghiệm train/validation

### Thiết kế và phạm vi dữ liệu

Nhóm xác nhận trước khi chạy rằng thí nghiệm dùng 11 đặc trưng gốc cùng 9 đặc trưng dẫn xuất, tree preprocessing hiện có, clipping `max(0, raw_prediction)`, MAE chính, RMSE/R² bổ sung. Fit chỉ trên train; validation chỉ dùng để đánh giá. Boundaries: train 10.437 dòng (2011-01-01 00:00–2012-03-15 23:00), validation 3.478 dòng (2012-03-16 00:00–2012-08-07 23:00), test 3.464 dòng (2012-08-08 00:00–2012-12-31 23:00). Chương trình chỉ dùng timestamps/count của test để xác nhận metadata, không chọn target, tạo X/y, predict hay tính metric test. Fingerprint cleaned dataset: `e9214426e557b2696f76a13d94da75d1e30284c0a52a364b68e1dc96b1b835c1`.

### Cấu hình và thực thi

Lệnh chạy: `python -m src.gradient_boosting_model --run-experiment`. Pipeline mới fit đúng một lần trên train với `loss="squared_error"`, `learning_rate=0.1`, `n_estimators=100`, `subsample=1.0`, `max_depth=3`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=None`, `random_state=42`, `n_iter_no_change=None`. Không truyền `criterion`: scikit-learn 1.9.1 đánh dấu tham số này deprecated và ineffective; estimator báo sentinel `deprecated`, còn hành vi mặc định được giữ. Không bật early stopping và không truyền `n_jobs`.

Tree preprocessing tạo CSR float64 với shape train `(10437, 116)` và validation `(3478, 116)`. Fit mất 2.579343 giây; train predict 0.266792 giây; validation predict 0.156402 giây; không có warning; 100 boosting stages đã fit. Feature importance có 116 giá trị hữu hạn, không âm, tổng bằng 1. `train_score_` có 100 giá trị; giá trị cuối 2287.163335 là training loss nội bộ, không phải MAE/RMSE và không phải validation loss. Không tạo staged metrics hoặc chọn stage.

### Kết quả metric

| Split | Prediction | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Train | Raw | 33.814250 | 47.824296 | 0.874276 |
| Train | Clipped | 33.631929 | 47.783238 | 0.874491 |
| Validation | Raw | 96.292048 | 131.590825 | 0.627697 |
| Validation | Clipped | 96.251529 | 131.586164 | 0.627724 |

Validation clipped MAE so với ba baseline: Global Mean cải thiện 48.733343%; Hourly Mean 28.225850%; Hour × Workingday Mean 23.514377%. Mục tiêu 20% so với Hourly Mean đạt trong lần chạy này. So với Linear Regression trên validation, MAE giảm 7.239121 (cải thiện 6.994952%); so với Random Forest, MAE tăng 6.152634 (improvement −6.828757%). Random Forest artifact được dùng làm mốc kỹ thuật cho thí nghiệm ban đầu, nhưng handoff vẫn PENDING; không coi đây là nghiệm thu Random Forest hoặc lựa chọn mô hình cuối.

MAE gap validation−train là 62.619600; RMSE gap là 83.802926; R² gap train−validation là 0.246768; validation/train MAE ratio là 2.861909. Đây là thống kê mô tả, không tự nó chứng minh overfitting. Có 315 dự đoán raw âm trên train (3.018109%) và 19 trên validation (0.546291%); clipping chỉ đặt dự đoán âm thành 0, không làm tròn.

### Artifact và trạng thái

Runner tạo 7 CSV và 1 JSON: `gradient_boosting_metrics.csv`, `gradient_boosting_baseline_comparison.csv`, `gradient_boosting_model_comparison.csv`, `gradient_boosting_validation_predictions.csv`, `gradient_boosting_prediction_diagnostics.csv`, `gradient_boosting_training_diagnostics.csv`, `gradient_boosting_generalization_diagnostics.csv`, `gradient_boosting_training_report.json`. Validation predictions có 3.478 dòng, ghép theo timestamp với Baseline, Linear Regression và Random Forest; residual dùng actual trừ clipped prediction. JSON ghi `test_evaluated=false`, `tuning_completed=false`, `cross_validation_completed=false`, `feature_selection_completed=false`, `model_exported=false`, `academic_acceptance=false`. Không tạo biểu đồ hoặc notebook trong 6D.2.

Kiểm thử mới dùng dữ liệu synthetic để kiểm tra so sánh metrics, ghép theo timestamp, công thức sai số, generalization diagnostics, strict-JSON-safe conversion, cấm test metrics và entrypoint mặc định an toàn. Nhóm cần tự kiểm chứng, giải thích kết quả, rà soát các mục evidence changed và hoàn thiện nhận định/nghiệm thu học thuật. Kết quả cấu hình ban đầu không phải tuyên bố hiệu năng triển khai.

Kiểm thử 6D.2: 12 reporting tests mới đạt; toàn suite đạt 342 passed, 0 failed, 0 skipped; `pip check` báo `No broken requirements found`. Snapshot kiểm thử ghi nhận 330 node ID trước và 342 sau, 12 thêm mới, 0 bị xóa. 136/136 file trong inventory bảo vệ trước đó giữ nguyên SHA-256. Trong 5 file bổ sung từ inventory 6D.1, chỉ tài liệu này thay hash vì được cập nhật nội dung bước 6D.2; bốn file còn lại khớp.


## Bước 6D.3 — Báo cáo kỹ thuật

Metrics raw/clipped từ artifact huấn luyện gốc:

| Split | Prediction | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| train | raw | 33.8142495903 | 47.8242964939 | 0.8742756527 |
| train | clipped | 33.6319293354 | 47.7832383731 | 0.8744914338 |
| validation | raw | 96.2920481365 | 131.5908250970 | 0.6276971975 |
| validation | clipped | 96.2515292822 | 131.5861640672 | 0.6277235715 |

Đây là thí nghiệm ban đầu. 6D.4 tính lại validation metrics từ prediction đã lưu.

Có 116 transformed và 20 grouped impurity importance; chúng có thể thiên lệch theo cơ hội chia/tương quan, không chứng minh nhân quả và không phải căn cứ tự động loại đặc trưng. Bảng cây có 100 dòng; depth min/mean/max = 3/3/3, node count mean 14.96, leaf count mean 7.98. Training loss cuối 2287.163335 là loss nội bộ squared_error, không phải validation MAE/RMSE.

Reporting 6D.3 tái dựng train-only ba lần: hai lượt dừng sau fit do giả định API loss/cột comparison sai; lượt ba hoàn tất và validation prediction khớp artifact (max abs diff 0). Tám artifact huấn luyện không đổi. Notebook có 15/15 code cell đã chạy. 11 PNG metadata 300 DPI; visual QA chưa xác nhận do OS từ chối quyền đọc ảnh.

## Bước 6D.4 — Nghiệm thu kỹ thuật và bàn giao

src/gradient_boosting_acceptance.py chỉ đọc artifact: không fit/predict/re-evaluate estimator. Module kiểm tra 27 artifact, metrics/alignment/errors, comparisons, importance, cây, loss, staged metrics, notebook, registers và checksum; tạo manifest, acceptance checks, handoff, final report và test inventory.

27 checks: 24 PASS, 0 FAIL, 3 PENDING. 200 staged rows dạng wide: 100 stage × 2 split, raw/clipped metrics cùng dòng; stage cuối khớp metric lưu. Train metrics đối chiếu training report; không giả định có train prediction file. 346 node ID cũ giữ nguyên, thêm 5 test; toàn suite 351 passed, 0 failed/skipped. pip check sạch; 171 checksum khớp.

PENDING gồm visual QA (11 ảnh chưa mở được), 16 nhận định/20 quyết định đặc trưng do nhóm hoàn thiện, và academic acceptance. Do visual QA chưa xác nhận, technical acceptance/handoff=PENDING; academic_acceptance=false. Không test, CV, tuning, stage selection hoặc feature selection.
