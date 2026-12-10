# Toàn vẹn bản nộp BikeSharingForecast

Bộ dữ liệu, model Random Forest đã khóa và bảng chỉ số Final Test giữ nguyên byte. Đường dẫn máy lưu trong dữ liệu lịch sử được đánh dấu `<redacted-local-profile>` hoặc `<historical-project-root>`.

Trường `source_checkpoint` dùng đường dẫn tương đối về checkpoint Outer Validation có SHA-256 khớp bản gốc. Tham số estimator, fingerprint và quyết định chọn model được giữ nguyên. Notebook 05 kiểm phiên bản Python 3.13.7 và giữ output đã lưu, ngoài đường dẫn được khử định danh.

- Dashboard và Dataset dùng contract và snapshot riêng với các tệp nguồn đã duyệt.
- Model Evaluation dùng registry riêng có SHA-256 pin trong mã. Các checksum nguồn và manifest metadata được đối chiếu theo byte.
- Analytics và Prediction giữ bằng chứng runtime đã có. Snapshot và manifest lịch sử tiếp tục ghi hash của lần nghiệm thu trước khi khử định danh. Kiểm lại toàn bộ cây hiện tại theo snapshot lịch sử có thể báo khác biệt.
- [Danh mục thay đổi](../outputs/application/submission_integrity/change_inventory.json) ghi đường dẫn, SHA-256 trước/sau và các tham chiếu lịch sử đã tìm được. Giá trị `before: null` chỉ tệp mới.
- Tài liệu phát hành của học phần được giữ ngoài bản nộp vì chưa xác minh quyền phân phối. Các artifact Gradient Boosting ban đầu còn thiếu được ghi trong README. Không tái huấn luyện để bổ sung.

