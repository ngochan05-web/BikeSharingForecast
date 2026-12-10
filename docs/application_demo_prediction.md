# Demo prediction và nghiệm thu Model Service — Bước 9B.3

## Phạm vi và quyền

9B.3 dùng hai confirmation record tách biệt: một quyền nạp đúng một lần cho Random Forest Reference final refit và một quyền gọi pipeline `predict` đúng hai lần. Lần nạp mới được xác minh bằng registry, manifest, provenance, SHA-256, configuration lock và môi trường. DEC14 đã xác nhận CSV chỉ dành cho output ứng dụng; các file được ghi trong thư mục demo, không ghi đè artifact nghiên cứu.

Model Service ghi ledger trước khi nạp và trước mỗi lần gọi predict. Nếu một thao tác lỗi, quyền tương ứng đã tiêu thụ và không tự retry. Mô hình được nạp lại trong cùng process với hai dự đoán, sau đó reference trong bộ nhớ được giải phóng.

## Dữ liệu giả định và dự đoán

Hai fixtures tổng hợp được tạo độc lập với dataset: một hàng lúc 08:00 và batch 24 giờ từ forecast origin 00:00 ngày 15/06/2026. Mỗi hàng có đúng 11 raw inputs; metadata như `row_identity`, timestamp, origin, forecast hour và nhãn giả định được giữ riêng khỏi model input.

Season code được nhập tường minh, không suy ra từ ngày. Calendar và thời tiết là giả định kỹ thuật; các giá trị thời tiết normalized không phải quan sát hoặc dự báo thời tiết. Pipeline fitted tự thực hiện feature engineering và preprocessing trong `predict`. Service không tạo thủ công 18 parent features hoặc 114 transformed columns. Kết quả giữ raw prediction, áp dụng `max(0, raw_prediction)`, và giữ nguyên độ chính xác khi lưu.

24 kết quả được tổng hợp từ prediction đã lưu; khi bằng nhau, giờ nhỏ hơn đứng trước. Không có ground truth nên không tính MAE, RMSE hay R². Tổng dự đoán là lượng thuê hệ thống dự kiến trong kịch bản giả định, không phải số xe cần điều chuyển.

## CSV, biểu đồ và giới hạn

CSV có `row_identity` cùng timestamp, forecast origin, forecast hour, model/configuration IDs, raw/clipped prediction và assumption labels. `row_identity` là trường mở rộng application-only để bảo toàn mapping của request; contract nghiên cứu không thay đổi. CSV được đọc lại để kiểm tra giá trị full precision và identity.

Biểu đồ 24 giờ được lưu ở 300 DPI và đã mở kiểm tra trực quan; tiêu đề, nhãn, đơn vị và chú thích giả định đều hiển thị. Đây là minh họa đầu ra service, không phải đánh giá nghiên cứu hay dự báo vận hành đã xác thực.

Không có research fit/refit, research evaluation, dataset access, external API, model-selection reopening hoặc Final Test reopening. Kết quả không xác nhận khả năng dự báo cho TP. Hồ Chí Minh hay giai đoạn 2026–2028. Academic acceptance và operational readiness vẫn `false`; quyền dùng model/predict không trở thành quyền runtime lâu dài.
