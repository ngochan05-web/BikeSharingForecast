# Random Forest trong Temporal Cross Validation

## Phạm vi Bước 7D.1

Module `src/random_forest_cv.py` chuẩn bị một Pipeline Random Forest riêng cho Temporal CV với schema đã xác nhận gồm 11 đầu vào gốc và 7 đặc trưng dẫn xuất. Pipeline dùng `create_cv_tree_preprocessing_pipeline()`: One-Hot Encoder học category trong lần fit của fold, biến số và nhị phân được passthrough, và không dùng StandardScaler. Category mới ở fold validation được xử lý bằng `handle_unknown="ignore"`. Số cột sau mã hóa phụ thuộc dữ liệu fit của từng fold.

Factory `build_random_forest_cv_pipeline()` tạo Pipeline mới, chưa fit, có thể clone. Mặc định khớp cấu hình tham chiếu 6C: 100 cây, squared error, độ sâu không giới hạn, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=1.0`, bootstrap bật, seed 42 và `n_jobs=2`. Chỉ năm tham số tuning được cho phép override; cấu hình đầu vào, preprocessing, metric, bootstrap, criterion và seed không bị thay đổi qua override.

`fit_random_forest_cv(X_train, y_train)` chỉ fit dữ liệu được caller truyền vào. `predict_random_forest_cv_with_diagnostics()` không fit lại, giữ index và cả raw/clipped predictions. Clipping áp dụng `max(0, raw_prediction)`. `evaluate_random_forest_cv()` chỉ chấp nhận `fold_validation` hoặc fixture synthetic, không nhận outer validation hay test.

## Scoring và đề xuất tuning

MAE sau clipping là tiêu chí chính; RMSE/R² là bổ sung. Scorer cho scikit-learn đặt `greater_is_better=False`, vì vậy score được trả theo dấu âm của clipped MAE. Mean fold MAE không trọng số sẽ là tiêu chí lựa chọn; population standard deviation (`ddof=0`) và pooled OOF MAE có vai trò bổ sung.

Proposal liệt kê 324 cấu hình từ không gian đã khai báo và 20 candidate duy nhất được sinh lặp lại được với seed 42. Năm fold tạo ngân sách dự kiến 100 candidate-fold fits; proposal loại cấu hình tham chiếu để reference CV được chạy riêng. Đây chỉ là đề xuất: `tuning_plan_approved=false`, tuning chưa bắt đầu và không có best candidate. Search-level parallelism đề xuất là 1, estimator `n_jobs=2`, tránh nested parallelism và không dùng `n_jobs=-1`.

## Kiểm chứng và giới hạn

Lệnh mặc định `python -m src.random_forest_cv` chỉ báo trạng thái. Lệnh `python -m src.random_forest_cv --run-synthetic-checks` kiểm tra metadata hợp đồng đã lưu và chạy fixture nhỏ; nó không nạp dataset nghiên cứu. Synthetic fit/predict không phải kết quả nghiên cứu. Readiness ở `step7d2_handoff.json` chỉ có nghĩa là có thể xem xét chạy reference CV trong bước riêng; cờ `research_execution_authorized` vẫn false.

Temporal CV hồi cứu dùng observed weather và gap 0 theo giả định nhóm về khả năng dùng nhãn đã hoàn tất. Hai điều kiện này chưa chứng minh hệ thống vận hành có forecast weather hoặc thời điểm nhãn sẵn có tương ứng. Nhóm cần rà soát proposal, xác nhận nguồn dữ liệu sẵn có theo forecast origin và tự hoàn thiện diễn giải. Chưa chạy Random Forest CV, tuning, đánh giá outer validation/test, chọn mô hình cuối hoặc nghiệm thu học thuật.

## B??c 7D.2 ? Reference temporal CV

Module th?c nghi?m t??ng minh: `src/random_forest_cv_experiment.py`. L?nh `python -m src.random_forest_cv_experiment` ch? b?o tr?ng th?i; `--run-reference-cv` ch?y nghi?n c?u v? c?n ???c ?y quy?n ri?ng. L??t 7D.2 ?? th?c hi?n ??ng 5 fits tr?n fold train outer-train v? 5 validation predicts, m?i fold d?ng pipeline m?i. C?u h?nh estimator l?y t? 7D.1: 100 c?y, squared error, kh?ng gi?i h?n depth, `max_features=1.0`, bootstrap, seed 42, `n_jobs=2`; kh?ng OOB ho?c warm start.

K?t qu? clipped/raw tr?ng nhau: mean-fold MAE 48.192181, population SD 15.932146, mean-fold RMSE 72.596920, mean-fold R? 0.684190; pooled OOF MAE 48.216571, RMSE 75.328963, R? 0.704076. So v?i Hourly Mean, MAE gi?m 23.5865% (mean-fold) v? 23.5185% (pooled); ??t ng??ng gi?m 20% trong c?c fold n?y. K?t qu? mean-fold MAE th?p h?n Hour ? Workingday Mean kho?ng 1.482% v? th?p h?n Linear Regression CV kho?ng 9.956%. ??y kh?ng ph?i quy?t ??nh m? h?nh cu?i.

Output g?m OOF predictions, fold/summary metrics, so s?nh Baseline v? Linear Regression, diagnostics, feature names/importances, grouped importances, th?ng k? 500 c?y, runtime, integrity checks, strict JSON report, execution log v? handoff 7D.3. Fit t?ng 188.803 gi?y; predict t?ng 0.668 gi?y. Impurity importance c? th? l?ch theo cardinality v? t??ng quan; kh?ng ph?i quan h? nh?n qu? hay feature selection. CV d?ng weather quan s?t l?ch s?, gap=0 theo gi? ??nh label availability ch?a x?c minh v?n h?nh. Kh?ng ch?y tuning, outer validation/test; `academic_acceptance=false`, `operational_readiness=false`.

Ki?m tra cu?i 7D.2: 500/500 pytest passed, 0 failed/skipped; 5 item m?i, 495 node ID tr??c ?? ???c gi? nguy?n. `pip check` s?ch. Snapshot 454 protected paths: 449 hash kh?ng ??i, 5 thay ??i ch? l? t?i li?u ???c cho ph?p, 0 ???ng d?n thi?u/ngo?i ph?m vi. Chi ti?t: `outputs/verification/random_forest_cv_7d2_test_inventory.json` v? hai snapshot SHA-256 7D.2.

## B??c 7D.3 ? Hyperparameter tuning

Tuning d?ng 20 candidate t? proposal 7D.1, 5 fold membership ?? x?c nh?n, ch? 10.437 outer-train rows, `random_state=42`, `n_jobs=2`, tu?n t?. Kh?ng d?ng `RandomizedSearchCV.fit`; code ch?y explicit loop ?? l?u OOF prediction/diagnostics v? checkpoint/resume m?i candidate-fold. Kh?ng c? refit ng?m. Artifact v? ranking chi ti?t xem `docs/random_forest_tuning.md` v? `outputs/cross_validation/random_forest/tuning/`.

Candidate ??ng ??u theo clipped mean-fold MAE l? `rf_cv_017` v?i MAE 47.440637, SD 16.231131; pooled OOF MAE 47.461034. C?u h?nh n?y ch? l? ?? xu?t ?? chuy?n sang b??c reporting/so s?nh theo quy tr?nh ?? duy?t; kh?ng ph?i m? h?nh cu?i. CV score c? th? l?c quan do selection bias. Kh?ng d?ng outer validation/test v? `academic_acceptance=false`.

## Báo cáo và biểu đồ 7D.4

Các bảng so sánh Random Forest Reference/Tuned, sáu phương pháp, theo fold, stability, residual/hourly error, runtime, complexity và Reference grouped importance nằm dưới `outputs/cross_validation/random_forest/reporting/`. Best searched candidate `rf_cv_017` chỉ là kết quả đứng đầu trong search đã chạy, không phải mô hình cuối. Tuned feature importance không có artifact; không tái fit để tạo. Xem report JSON và `docs/random_forest_cv_reporting.md` để biết timestamp/boundary metadata đã được khôi phục trong bộ nhớ mà không thay artifact nguồn.

### B??c 7D.5 ? ki?m tra b?n giao
Acceptance module ch? ??c c?c artifact CV ?? l?u, x?c minh candidate-fold/checkpoint completeness, alignment timestamp v? metrics; kh?ng t?i fit. Timestamp tuning g?c b? serialize th?nh epoch nanoseconds t? row positions; ??i chi?u membership/order/actual ??c l?p cho ph?p t?o b?o c?o kh?i ph?c ri?ng, kh?ng s?a OOF/checkpoint g?c. Handoff chu?n b? Gradient Boosting CV ph? thu?c vi?c to?n b? ki?m tra k? thu?t v? checksum ??t; kh?ng ph?i nghi?m thu h?c thu?t hay cho ph?p ch?y CV.

## K?t qu? nghi?m thu k? thu?t 7D.5

?? x?c minh 86 artifact t?ng h?p (9 preparation, 18 reference, 21 tuning summary, 38 reporting) v? 186 file v?t l? t?nh c? 100 checkpoint. L?i timestamp b?t ngu?n t? `pd.Timestamp(int)` di?n gi?i positional `RangeIndex` th?nh nanosecond k? t? epoch; fold boundary c?ng t?ng l?u row position. Acceptance kh?i ph?c metadata ri?ng trong b? nh?/artifact acceptance qua `(fold_id, row_identifier)` ??i chi?u ch?nh x?c membership c? th? t?, sau ?? ??i chi?u actual v?i Reference. To?n b? 100 checkpoint v? 105.020 OOF rows (bao g?m 5.251 d?ng c?a `rf_cv_017`) kh?p row identity, actual, prediction v? sai s?; artifact ngu?n kh?ng b? s?a.

T?o acceptance manifest, checks, timestamp alignment audit, recovery report, final report v? handoff. 20 PNG ?? ???c xem qua contact sheet; 10 h?nh quan tr?ng c?ng ???c m? ri?ng. Notebook 06 kh?ng ??i n?n t?i s? d?ng b?ng ch?ng 23/23 code cells th?nh c?ng. Regression tests timestamp d?ng fixture synthetic. Full suite: 532 passed, 0 failed, 0 skipped; 8 item m?i, b?o to?n 524 node ID c?. `pip check` s?ch. Handoff ch? cho ph?p chu?n b? Gradient Boosting CV khi ki?m tra k? thu?t v? SHA ??t; kh?ng cho ph?p ch?y CV/tuning. `academic_acceptance=false`; kh?ng d?ng outer validation/test, kh?ng refit v? kh?ng fit/predict nghi?n c?u trong 7D.5.

C?c gi?i h?n c?n l?i: candidate selection tr?n c?ng CV folds c? selection bias; weather l? quan s?t l?ch s?; gap=0 ph? thu?c gi? ??nh label availability c?a nh?m; schema 18 ??c tr?ng ch?a ph?i feature selection cu?i; tuned feature importance kh?ng c? do kh?ng refit; ch?a c? nghi?m thu h?c thu?t ho?c operational readiness.
