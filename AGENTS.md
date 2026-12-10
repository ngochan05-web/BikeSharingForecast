# Quy tắc làm việc trong dự án BikeSharingForecast

## Phạm vi và thứ tự công việc

- Tuân thủ quy trình 10 bước trong `docs/project_progress.md`.
- Chỉ thực hiện bước được người dùng yêu cầu; không tự chuyển sang bước kế tiếp.
- Trước khi sửa tệp, phải kiểm tra nội dung hiện có và giữ nguyên thay đổi không liên quan.

## Dữ liệu và thực nghiệm

- Không tạo dữ liệu giả rồi trình bày như dữ liệu thực.
- Không bịa kết quả, số liệu, biểu đồ, nguồn hoặc trích dẫn.
- Không chỉnh sửa dữ liệu trong `data/raw/`; dữ liệu xử lý phải lưu ở vị trí khác.
- Mọi thống kê học từ dữ liệu, gồm baseline và tiền xử lý, chỉ được fit trên phần huấn luyện tương ứng.
- Dữ liệu có yếu tố thời gian phải được chia theo thời gian; không chia ngẫu nhiên nếu chưa có lý do được nhóm phê duyệt.
- Không sử dụng tập test để chọn mô hình hoặc tinh chỉnh siêu tham số.
- Cố định `random_state=42` khi thuật toán hỗ trợ và ghi lại môi trường/tham số để tái lập.

## Chống rò rỉ dữ liệu

- Không dùng `casual` hoặc `registered` làm đầu vào khi mục tiêu là `cnt`, vì `cnt = casual + registered`.
- Chỉ dùng đặc trưng có thể biết tại thời điểm cần dự đoán; mọi đặc trưng trễ, cuộn hoặc tổng hợp phải chỉ sử dụng quá khứ.
- Pipeline tiền xử lý phải được fit riêng trên tập train của mỗi lần chia.

## Chất lượng mã và tài liệu

- Dùng tiếng Việt cho tài liệu hướng dẫn; giữ thuật ngữ tiếng Anh chuyên ngành khi giúp tránh mơ hồ.
- Ưu tiên mã mô-đun, tên rõ nghĩa, đường dẫn tương đối và cấu hình tập trung.
- Trước khi hoàn tất thay đổi mã, chạy kiểm tra phù hợp và báo rõ phần chưa kiểm tra được.
- Không ghi đè `.venv`, `requirements.txt` hoặc tệp của người dùng nếu chưa được yêu cầu rõ ràng.
- Mọi hỗ trợ đáng kể bằng AI phải được ghi trong `docs/AI_USAGE.md`.

## Liêm chính học thuật

- AI đóng vai trò trợ giảng: giải thích, đưa khung, gợi ý, kiểm tra và hỗ trợ sửa lỗi.
- Nhóm sinh viên phải tự xác nhận quyết định, hoàn thiện phân tích, kiểm chứng nguồn và có khả năng giải thích mã/kết quả khi vấn đáp.

