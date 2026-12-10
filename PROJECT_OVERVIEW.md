# Tổng quan dự án BikeFlow AI

## Đề tài

**Dự đoán nhu cầu thuê xe đạp công cộng (UCI Bike Sharing)** là đồ án học phần **Lập trình cho Trí tuệ nhân tạo và Khoa học dữ liệu**. Ứng dụng minh họa có tên **BikeFlow AI**. Bài toán ước lượng tổng số lượt thuê xe (`cnt`) theo giờ tại Washington D.C.

## Dữ liệu

Dự án sử dụng UCI Bike Sharing Dataset, do Hadi Fanaee-T công bố năm 2013, DOI [10.24432/C5W894](https://doi.org/10.24432/C5W894), giấy phép CC BY 4.0. Bộ dữ liệu theo giờ bao phủ năm 2011–2012. Tóm tắt dữ liệu đã lưu ghi nhận 17.379 dòng và 17 cột; một tài liệu lịch sử ghi 17.389 dòng. Sai khác này được giữ nguyên như một giới hạn tài liệu, không đối chiếu bằng cách mở dữ liệu nguồn trong gói này.

Các đầu vào mô hình gồm thông tin thời gian/lịch và thời tiết. `casual` và `registered` bị loại khỏi đầu vào vì là thành phần trực tiếp của `cnt`. Dữ liệu được chia theo thời gian; các giờ không có quan sát không được xem như lượt thuê bằng 0.

## Quy trình nghiên cứu

Quy trình gồm tìm hiểu và làm sạch dữ liệu, phân tích khám phá (EDA), chuẩn bị đặc trưng, xây dựng baseline và mô hình hồi quy, đánh giá theo thời gian, phân tích sai số, rồi tích hợp kết quả đã lưu vào ứng dụng. Tiền xử lý được tổ chức trong Pipeline/ColumnTransformer để học trên phần dữ liệu huấn luyện tương ứng. Final Test được giữ riêng cho đánh giá cuối, không dùng để chọn mô hình. Các cấu hình có hỗ trợ dùng `random_state=42`.

Các phương pháp được khảo sát gồm baseline, Linear Regression, Random Forest và Gradient Boosting. Mô hình cuối là **Random Forest Reference** với 100 cây. Đầu vào thô có 11 đặc trưng; schema đặc trưng cha có 18 đặc trưng và biểu diễn sau tiền xử lý có 114 đặc trưng. Người dùng ứng dụng chỉ nhập các đầu vào thô qua giao diện.

## Kết quả Final Test

Bảng dưới lấy từ artifact Final Test đã lưu và chỉ phản ánh 3.464 quan sát của tập Test. MAE và RMSE đo sai số theo lượt thuê/giờ; R² mô tả mức độ phù hợp, không phải phần trăm dự đoán chính xác.

| Phương pháp | MAE | RMSE | R² |
|---|---:|---:|---:|
| Global Mean | 174.722257 | 232.142978 | -0.110865 |
| Hourly Mean | 113.450937 | 166.990418 | 0.425178 |
| Hour × Workingday Mean | 101.181910 | 144.516371 | 0.569489 |
| **Random Forest Reference** | **86.259093** | **123.083460** | **0.687716** |

Random Forest Reference giảm MAE 23.967933% so với Hourly Mean trên cùng Final Test. Không gộp các chỉ số Validation hoặc Cross-validation vào bảng này.

## Ứng dụng

BikeFlow AI có năm trang đang hoạt động: Dashboard, Dataset, Data Analytics, Model Evaluation và Demand Prediction. Trang dự đoán minh họa đầu ra cho một giờ hoặc 24 giờ, có biểu đồ và xuất CSV. Các đầu vào thời tiết là giả định người dùng chọn; kết quả không có ground truth để đánh giá độ chính xác cho từng lượt demo.

## Cấu trúc gói

- `app.py`, `bikeflow_app/`: ứng dụng Streamlit và các dịch vụ.
- `src/`: mã nghiên cứu và xử lý.
- `notebooks/`: notebook nghiên cứu; bản trong gói đã bỏ output thực thi.
- `data/raw/Readme.txt`: mô tả dữ liệu được phép chia sẻ; không kèm CSV dữ liệu.
- `outputs/`: các bảng, biểu đồ và metadata tổng hợp đã chọn.
- `docs/`, `document/`: tài liệu dự án và hướng dẫn học phần.
- `tests/`: kiểm thử.
- `Screenshots/`: ảnh chụp giao diện có sẵn.

## Giới hạn

Kết quả dựa trên dữ liệu lịch sử Washington D.C. giai đoạn 2011–2012, chưa được xác minh cho Việt Nam, điều kiện hiện tại hoặc vận hành thực tế. Demo dùng các điều kiện giả định và không phải dự báo thời tiết thực. Một số đầu vào thời tiết trên giao diện dùng mức tương đối do tài liệu dự án còn sai khác về công thức/đơn vị quy đổi. Ứng dụng là minh họa học thuật, không dự đoán nhu cầu tại từng trạm hay số xe cần điều phối.
