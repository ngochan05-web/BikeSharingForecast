# Bước 8D — Giải thích mô hình và Feature Importance

## Phạm vi

Bước này tổng hợp các Mean Decrease in Impurity (MDI) và độ phức tạp cây đã được lưu từ final refit của Random Forest Reference trên Development. Không nạp mô hình, đọc lại dataset, fit, predict, tính permutation importance, SHAP, PDP hoặc ICE. Importance mô tả cách mô hình đã fit sử dụng các cột khi chia nhánh; nó không cho biết chiều tác động, quan hệ nhân quả, giải thích cục bộ hay mức giảm hiệu năng khi bỏ một đặc trưng.

Quy ước nhóm đặc trưng và các ngưỡng tích lũy 50%, 75%, 80%, 90%, 95% được nhóm xác nhận cho mục đích mô tả của riêng Bước 8D. Chúng không phải feature selection hay nghiệm thu học thuật. Student interpretation/reviewer được để trống.

## Nguồn và schema

Nguồn chính là diagnostics final refit đã lưu: 114 transformed feature names/importance values, structured parent mapping về 18 đặc trưng CV, grouped parent importance và 100 dòng tree statistics. Configuration, preprocessing và Development membership fingerprints được đối chiếu với hồ sơ final refit đã khóa. Final model là Random Forest Reference; các kết quả RF Tuned/CV không được dùng thay thế.

Schema gồm 11 raw input và 7 derived features. Sau one-hot encoding có 114 cột transformed trong final refit. Categorical có 7 parent, binary 3, numerical 8. Hai peak flags không thuộc schema. Feature mapping dựa trên trường parent đã lưu, không tách tên one-hot để suy luận.

Ba family được nhóm xác nhận: Temporal, Calendar and day type, Environmental. `hour_workingday` được đặt trong Calendar and day type. Tổng importance được cộng từ giá trị đã lưu; không fit lại mô hình sau khi bỏ feature.

## Kết quả mô tả

Các bảng xếp hạng, parent/family aggregation, preprocessing-type aggregation, cumulative importance, importance concentration, complexity và reconciliation nằm trong `outputs/error_analysis/interpretation/`. Cumulative threshold là số cột nhỏ nhất trong bảng xếp hạng cần để đạt hoặc vượt ngưỡng tương ứng; đây chỉ là mô tả mức tập trung MDI.

Saved tree statistics cho phép báo cáo 100 cây, depth và node/leaf counts. Per-tree feature importance không có trong hồ sơ; không trích xuất bằng cách nạp model. Bối cảnh EDA chỉ dùng bảng correlation outer-train đã lưu. Metrics Final Test và prediction direction chỉ được dẫn lại làm bối cảnh tổng hợp, không tạo attribution theo feature.

## Hạn chế

MDI có thể thiên về biến có nhiều cơ hội chia nhánh; one-hot representation ảnh hưởng cách cộng importance; đặc trưng tương quan có thể chia sẻ hoặc tập trung importance. Các cặp/nhóm liên quan gồm `temp`/`atemp`, giờ và sin/cos giờ, tháng và sin/cos tháng, weekday/weekend, `hr`/`workingday`/`hour_workingday`, cùng `hr`/`day_period`. Không tính correlation mới, không loại feature và không diễn giải importance thấp là vô dụng.

Evidence phản ánh một mô hình fit trên Development của Capital Bikeshare tại Washington D.C. giai đoạn 2011–2012. Weather lịch sử quan sát không tương đương weather forecast sẵn có tại forecast origin. Kết quả không xác nhận hiệu năng hiện đại, ở TP.HCM, cho giai đoạn 2026–2028, hoặc cho điều phối theo trạm. Phân tích là hậu nghiệm, không mở lại lựa chọn mô hình hay đánh giá Test.

Hai provenance limitation được kế thừa từ Bước 7 vẫn được ghi nhận: giới hạn historical SHA before-digest và provenance file tạm Gradient Boosting đang PENDING. Dữ liệu nguồn không được đọc hoặc băm lại trong Bước 8D do giới hạn phạm vi.

## Biểu đồ và Notebook

Tạo 9 biểu đồ mới và tái sử dụng 2 biểu đồ đã được xem ở nghiệm thu 7G.6. Chín hình mới được mở riêng để QA trực quan; figure manifest lưu dimensions, DPI, bytes, SHA-256 và trạng thái QA. Notebook 08 được nối thêm phần 8D, giữ nguyên source prefix 27 cell 8B/8C, và đọc artifact đã lưu. Notebook chạy thành công 20/20 code cells.

## Kiểm chứng và bàn giao

Synthetic regression tests kiểm tra provenance/scope contracts, schema và mapping, aggregation, threshold, ranking xác định, reconciliation, strict JSON, handoff gating và việc không gọi fit/predict/model loading. Nhóm cần tự viết diễn giải học thuật dựa trên bảng và hình đã lưu. `academic_acceptance=false` và `operational_readiness=false`.

Chi tiết kết quả thực thi, test inventory, SHA comparison và readiness nằm trong `outputs/error_analysis/interpretation/model_interpretation_verification.json` và `step8e_handoff.json`. Handoff chỉ mở bước chuẩn bị tiếp theo nếu các mandatory technical checks đều đạt; Bước 8E chưa được thực hiện.
