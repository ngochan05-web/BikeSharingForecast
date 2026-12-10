# Random Forest Regressor — Bước 6C.1

## Phạm vi hiện tại

Module `src/random_forest_model.py` cung cấp các API kỹ thuật cho Random Forest Regressor. Ở Bước 6C.1, module chỉ được kiểm thử bằng fixture synthetic nhỏ. Chưa fit trên dữ liệu nghiên cứu, chưa tạo metric thực nghiệm, chưa đánh giá validation/test, chưa tuning và chưa cross-validation. Schema 20 đặc trưng vẫn là schema ứng viên; quyết định cuối cùng thuộc về nhóm.

## Nguyên lý

Random Forest là tập hợp nhiều Decision Tree. Với cấu hình bootstrap, mỗi cây được fit trên một mẫu bootstrap của dữ liệu fit; ở mỗi nút, cây xem xét tập đặc trưng theo cấu hình `max_features`. Với hồi quy, dự đoán của rừng là trung bình dự đoán từ các cây. Cách kết hợp này có thể giảm độ biến động so với một cây đơn lẻ, nhưng không bảo đảm loại bỏ overfitting hoặc cải thiện kết quả cho dữ liệu thời gian.

Pipeline ghép `BikeFeatureEngineer`, tree `ColumnTransformer` và `RandomForestRegressor`. Nhánh tree dùng One-Hot Encoding cho categorical, passthrough cho numeric và binary. Numeric không được StandardScaler vì phép chia nhánh của cây dựa trên thứ tự/ngưỡng giá trị; scaling tuyến tính không cần thiết cho cách chia này. Encoder chỉ học categories trong lần `fit`.

## Cấu hình khởi tạo

`n_estimators=100`, `criterion="squared_error"`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=1.0`, `bootstrap=True`, `random_state=42`, `n_jobs=2`. Đây là cấu hình ban đầu được yêu cầu, chưa phải kết quả tuning. Factory nhận `estimator_params` tùy chọn để unit test synthetic có thể dùng số cây nhỏ hơn; tùy chọn đó không thay cấu hình mặc định.

## API

- `build_random_forest_pipeline(...)` tạo Pipeline mới, chưa fit.
- `validate_random_forest_inputs(X, y=None)` dùng validator schema hiện có của dự án.
- `fit_random_forest(X_train, y_train, ...)` tạo Pipeline mới và fit trên đúng dữ liệu truyền vào; caller chịu trách nhiệm chỉ truyền train.
- `predict_random_forest_with_diagnostics(pipeline, X)` chỉ predict, giữ index, trả raw/clipped prediction cùng diagnostics. Clipping dùng quy tắc chung `max(0, raw)` để tương thích với quy ước dự án; không có bước fit khi predict.
- `evaluate_random_forest(y_true, raw_prediction, clipped_prediction, split=...)` chỉ cho `train` hoặc `validation`, kiểm tra alignment và quy tắc clipping, rồi tái sử dụng metrics trong `src/metrics.py`. Không cho đánh giá test trong giai đoạn hiện tại.

## Giới hạn và việc nhóm cần kiểm chứng

Không dùng casual, registered hoặc cnt làm đầu vào; không đưa metadata định danh/thời gian thô vào X. Dự đoán Random Forest hồi quy thường là trung bình các target trong lá và vì vậy thường không âm khi target fit không âm; clipping vẫn được giữ để áp dụng cùng chính sách giữa các mô hình. Nhóm cần xác nhận danh sách đặc trưng ứng viên, giải thích cấu hình và giới hạn, xem xét các quyết định còn pending trong feature register, và tự diễn giải kết quả khi có thí nghiệm ở bước sau. Việc kiểm thử synthetic hiện tại chỉ xác minh hành vi mã, không phải bằng chứng chất lượng mô hình nghiên cứu hay nghiệm thu học thuật.


## Kết quả Bước 6C.2 — thí nghiệm ban đầu

Nhóm xác nhận dùng schema ứng viên 20 đặc trưng và chính sách clipped prediction cho thí nghiệm Random Forest ban đầu. Quyết định này chỉ áp dụng cho lần thử nghiệm so sánh, chưa chốt schema cuối cùng. Feature Decision Register được giữ nguyên; sáu mục evidence changed và nghiệm thu học thuật vẫn chờ nhóm rà soát.

Pipeline 100 cây được fit một lần trên 10.437 dòng train, rồi đánh giá train và validation theo ranh giới thời gian đã lưu. Tree preprocessing tạo ma trận CSR (10.437, 116) và (3.478, 116). Thời gian fit gốc là 49,823 giây. Không sử dụng test để fit, predict hoặc tính metric.

| Split | Prediction | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Train | Raw | 9,671087 | 15,715991 | 0,986423 |
| Train | Clipped | 9,671087 | 15,715991 | 0,986423 |
| Validation | Raw | 90,098895 | 123,335567 | 0,672944 |
| Validation | Clipped | 90,098895 | 123,335567 | 0,672944 |

Validation clipped MAE thấp hơn Hourly Mean 32,813831% và Linear Regression 12,940063% trên cùng split. Không có prediction âm trong train/validation của lần thử nghiệm này nên clipping không đổi dự đoán. Đây là kết quả ban đầu, chưa phải lựa chọn mô hình cuối hoặc bằng chứng nhân quả. Train-validation MAE gap 80,427808 là mô tả khoảng cách, không tự nó kết luận overfitting.

## Bước 6C.3 — Báo cáo kỹ thuật và biểu đồ

Không lưu fitted estimator ở 6C.2. Để lấy impurity-based feature importance và cấu trúc cây, báo cáo đã tái dựng Pipeline đúng cấu hình một lần trên train. Dự đoán validation tái dựng khớp tuyệt đối với dự đoán đã lưu (max absolute difference 0); metric tái dựng train/validation khớp CSV gốc trong dung sai rtol=1e-10, atol=1e-10. Thời gian fit ban đầu vẫn được giữ nguyên trong báo cáo huấn luyện; lần tái dựng mất khoảng 45,145 giây và được ghi riêng.

Đã tạo bảng importance 116 cột, tổng hợp 20 đặc trưng ứng viên, thống kê 100 cây, so sánh generalization cho Linear Regression/Random Forest, 15 câu hỏi kèm bằng chứng để nhóm tự viết nhận định, báo cáo JSON và 10 biểu đồ 300 DPI. Importance impurity có thể thiên lệch theo số cơ hội chia; đặc trưng tương quan có thể chia sẻ hoặc che lấp importance. Tổng hợp One-Hot không loại bỏ thiên lệch, và importance không chứng minh nhân quả hay tự quyết định loại đặc trưng.

Notebook 05 đọc các artifact đã xác minh, không fit lại mô hình. Nhóm cần tự hoàn thiện nhận định, rà soát sáu mục evidence changed và nghiệm thu học thuật. Chưa đánh giá test, chưa chạy CV/tuning, chưa chọn mô hình cuối.


Kiểm tra kết thúc: toàn suite thực tế đạt 297/297; reporting module đạt 7/7; `pip check` báo không có dependency lỗi. Notebook 05 có 31 cell, gồm 12/12 code cell đã thực thi và không có error output. Cả 10 PNG được xem trực quan qua bảng tổng quan; 108/108 checksum được bảo vệ khớp.

## Bước 6C.4 — Nghiệm thu kỹ thuật và bàn giao Random Forest (2026-12-06)

Audit 23 artifact đã có (11 CSV, 2 JSON, 10 PNG) mà không huấn luyện lại; tạo manifest, 26 dòng acceptance checks, test inventory, handoff JSON và final report JSON. Kiểm tra metric/prediction, so sánh Baseline/LR, 116 importance, mapping 20 đặc trưng, 100 cây, temporal boundaries, feature register, notebook và mã nguồn. Tất cả 23 artifact đầu vào đọc được, đủ schema/kích thước; validation metric được tính lại từ 3.478 prediction; không tìm thấy kết quả test.

Snapshot đầu/cuối của 129 file (101 file theo các nhóm bảo vệ đã ghi nhận, 23 artifact RF và 5 file mã/test/notebook RF) khớp SHA-256. Acceptance checks: 22 PASS, 0 FAIL, 4 PENDING. Ba mục PENDING thuộc diễn giải/feature decisions/nghiệm thu của nhóm; mục còn lại là đối chiếu lịch sử test. Academic acceptance vẫn false; handoff readiness đang PENDING cho đến khi có thể xác minh test history cũ.

Đối chiếu test: trước khi thêm test C6.4, `pytest --collect-only -q` thu được 297 mục (mốc C6.2 được báo cáo là 296); hai module RF có 16 model tests + 7 reporting tests = 23 (mốc cũ được báo cáo là 22). C6.4 thêm 4 test item, tổng suite hiện tại 301. C6.3 từng ghi “6 test mới”, nhưng không có Git repository hoặc snapshot/log collection cũ đọc được; thư mục pytest tạm của người dùng bị từ chối truy cập và không được kiểm tra để đối chiếu danh sách; mức tăng tổng thể trước C6.4 chỉ là một item. Không có bằng chứng test cũ bị xóa/làm yếu, nhưng thiếu snapshot nên không thể loại trừ tuyệt đối.

Chạy cuối: toàn suite 301 passed, 0 failed, 0 skipped; 4 acceptance tests mới passed; `pip check` sạch. Không fit lại, không đánh giá test, không CV/tuning. Ba mục PENDING học thuật và tình trạng nghiệm thu kỹ thuật có giải thích trong `random_forest_final_report.json`.
