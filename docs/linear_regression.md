# Linear Regression — thử nghiệm ban đầu

## Mục đích và phạm vi

Thử nghiệm dự đoán `cnt` (lượt thuê mỗi giờ) bằng Linear Regression trên dữ liệu UCI Bike Sharing tại Washington, D.C. giai đoạn 2011–2012. Các artifact kỹ thuật được tạo ở Bước 6B.2.4 và tổng hợp ở Bước 6B.3. Fit chỉ dùng 10.437 dòng train; validation gồm 3.478 dòng dùng đánh giá theo thời gian. Tập test 3.464 dòng chưa được predict hoặc đánh giá.

## Mô hình và Pipeline

Mô hình tuyến tính có dạng `ŷ = β₀ + Σ βⱼxⱼ`, trong đó các hệ số được ước lượng bằng cách giảm tổng bình phương sai số. Pipeline hiện hữu áp dụng feature engineering và preprocessing bên trong cùng estimator trước `LinearRegression(fit_intercept=True, positive=False)`. Encoder và scaler được fit trong Pipeline chỉ trên train. Schema ứng viên gồm 11 đặc trưng gốc và 9 đặc trưng dẫn xuất; lần tái dựng hệ số thu được số chiều transformed thực tế từ API Pipeline, không giả định trước số cột.

Categorical được One-Hot Encoding; numerical được StandardScaler theo chiến lược linear preprocessing; binary được passthrough. Dùng Pipeline giúp các phép biến đổi gắn với mô hình và tránh fit preprocessing trên validation. Tái dựng hệ số của Bước 6B.3 tạo Pipeline mới, fit lại trên train để đọc coefficient names/values, rồi so khớp dự đoán và metric train/validation với artifact đã lưu. Đây không phải lần huấn luyện mới để chọn mô hình; không dùng test.

## Dự đoán và đánh giá

`fit_linear_regression(X_train, y_train)` kiểm tra đầu vào, tạo Pipeline mới và fit train. `predict_with_diagnostics(pipeline, X)` trả cả dự đoán raw và clipped cùng chẩn đoán; clipping được nhóm chọn cho thử nghiệm ban đầu theo `clipped = max(0, raw)`. `evaluate_linear_regression(y_true, raw_prediction, clipped_prediction, split)` tính riêng metric cho hai dạng dự đoán.

MAE là metric chính; RMSE và R² là metric bổ sung. Dự đoán giữ độ chính xác đầy đủ khi tính metric; việc làm tròn chỉ dành cho hiển thị. Artifact huấn luyện gốc ở `outputs/models/linear_regression/linear_regression_training_report.json` và các CSV cùng thư mục. Báo cáo trình bày ở `linear_regression_report.json`; bảng hệ số, nhận định và sáu hình nằm cạnh đó.

Từ thư mục gốc, có thể chạy lại phần báo cáo bằng `\.venv\Scripts\python.exe -m src.linear_regression_reporting`. Lệnh xác minh artifact huấn luyện và tái fit trên train để trích hệ số; không sử dụng tập test.

## Kết quả kỹ thuật cần đọc cùng nhóm

Validation clipped MAE được tái kiểm tra từ dự đoán đã lưu và đối chiếu với Baseline trên cùng split. Các số liệu đầy đủ được lưu trong CSV/JSON thay vì chép lại thành nguồn thứ hai. Hình tuần đầu hiển thị các timestamp thực tế; giờ thiếu được để trống, không điền hoặc nội suy. Tập test không được sử dụng.

## Giới hạn diễn giải

Hệ số hồi quy không phải feature importance và không chứng minh quan hệ nhân quả. Numerical đã được scale, nên không so sánh trực tiếp độ lớn hệ số của chúng với hệ số categorical/binary. Đặc trưng có quan hệ xác định như `hr` với mã hóa chu kỳ hoặc `weekday` với `is_weekend`, cùng tương quan giữa `temp` và `atemp`, có thể gây dư thừa/đa cộng tuyến. One-Hot đầy đủ cùng intercept có thể tạo phụ thuộc tuyến tính. Các vấn đề này làm hệ số riêng lẻ nhạy với đặc tả; không tự dùng trị tuyệt đối để loại biến.

Kết quả dựa trên một giai đoạn lịch sử Washington, D.C. và một validation theo thời gian. Chúng không chứng minh hiệu quả ở địa điểm hoặc giai đoạn khác, không xác nhận dự báo vận hành 2026–2028, và chưa có đánh giá test. Đặc trưng giờ cao điểm được gợi ý từ EDA trên train; điều này cần được ghi nhận khi thiết kế cross-validation sau này. Sáu mục feature register báo evidence changed nhưng thiếu snapshot số liệu cũ, nên nhóm cần xem xét bằng chứng hiện tại và xác nhận lựa chọn cuối.

## Nội dung nhóm cần hoàn thiện

- Đọc và giải thích Pipeline, các phép biến đổi, các metric và ý nghĩa chẩn đoán.
- Tự viết nhận định vào `linear_regression_observations.csv`; các ô này được để trống.
- Rà soát sáu mục bằng chứng thay đổi và các giới hạn của feature register.
- Kiểm chứng ảnh, bảng và báo cáo với kết quả chạy; tự hoàn thiện phần học thuật theo hướng dẫn giảng viên.
- Nghiệm thu học thuật do nhóm thực hiện; báo cáo kỹ thuật không thay cho nghiệm thu.



## Hồ sơ nghiệm thu kỹ thuật Bước 6B.4

Bộ kiểm tra tại src/linear_regression_acceptance.py đọc artifact đã lưu; không huấn luyện lại, không tính metric trên test và không thay đổi schema hay dữ liệu. Manifest liệt kê tám bảng/báo cáo và sáu PNG kèm kích thước, checksum và metadata ảnh. linear_regression_acceptance_checks.csv ghi 22 điều kiện với trạng thái thực tế; linear_regression_handoff.json lưu cấu hình, metric train/validation, baseline, chính sách dự đoán, giới hạn và điều kiện so sánh về sau. Báo cáo cuối phân biệt nghiệm thu kỹ thuật với nghiệm thu học thuật.

Kết quả: 19 tiêu chí kỹ thuật PASS, 0 FAIL, 3 PENDING; 274 test passed, pip check sạch; 93 file được bảo vệ khớp SHA-256. PENDING gồm quyết định đặc trưng cần nhóm rà soát, 12 nhận định sinh viên để trống và nghiệm thu học thuật. Tập test chưa đánh giá; chưa CV/tuning hoặc xuất model. Sáu mục feature evidence changed không thể dựng lại chênh lệch cũ-mới vì thiếu snapshot trước đó.
