# Tìm hiểu dữ liệu — Bước 2

> Trạng thái: **mã và báo cáo đã hoàn thiện; chờ nhóm đọc, giải thích và nghiệm thu**. Các số dưới đây được sinh từ lần chạy thực tế ngày 2026-11-27; không phải kết quả làm sạch hay mô hình hóa.

## 1. Tệp dữ liệu

| Tệp | Dung lượng | Khả năng đọc / vai trò |
|---|---:|---|
| `data/raw/hour.csv` | 1.156.736 byte | Pandas đọc thành công; dữ liệu chính |
| `data/raw/day.csv` | 57.569 byte | Tồn tại; dữ liệu ngày để đối chiếu |
| `data/raw/Readme.txt` | 5.607 byte | Đọc thành công; mô tả đi kèm bộ dữ liệu |

Checksum SHA-256 trước và sau lần chạy hoàn chỉnh giống nhau cho cả ba tệp. Điều này chứng minh lần chạy khảo sát này không sửa raw; không dùng kết quả đó để tuyên bố về mọi thao tác trước thời điểm ghi checksum.

## 2. Thông tin tổng quan sơ bộ đã xác minh

- Kích thước `hour.csv`: **17.379 dòng × 17 cột**.
- Cột: `instant`, `dteday`, `season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`, `casual`, `registered`, `cnt`.
- Dtype khi đọc mặc định: `dteday` là `str`; `temp`, `atemp`, `hum`, `windspeed` là `float64`; các cột còn lại là `int64`.
- Khoảng timestamp: **2011-01-01 00:00:00 đến 2012-12-31 23:00:00**.
- Có 731 ngày và 17.379 timestamp phân biệt.
- Dữ liệu đang tăng dần theo timestamp.

Notebook đã chạy thành công và lưu kết quả `head`, `tail`, bộ nhớ, `nunique` cùng các báo cáo tổng hợp. Dung lượng DataFrame theo `memory_usage(deep=True)` là 2.537.466 byte.

## 3. Giá trị thiếu

Chương trình xác nhận cả 17 cột đều có `missing_count = 0` và `missing_percentage = 0%`. Bảng chính thức có 17 dòng tại `outputs/data_understanding/column_summary.csv`; mọi dòng đều thỏa `non_null_count + missing_count = total_rows`.

## 4. Biến mục tiêu `cnt`

| Chỉ số | Giá trị kiểm tra trực tiếp |
|---|---:|
| Dtype | int64 |
| Nhỏ nhất | 1 |
| Lớn nhất | 977 |
| Trung bình | 189,4631 |
| Trung vị | 142 |
| Độ lệch chuẩn mẫu | 181,3876 |
| Bằng 0 | 0 |
| Âm | 0 |
| Thiếu | 0 |
| `cnt = casual + registered` | 17.379 đúng; 0 sai |

Các số toàn bộ dữ liệu chỉ dùng mô tả/chất lượng. Không dùng chúng để xây baseline, chọn đặc trưng hoặc tinh chỉnh mô hình.

## 5. Kiểm tra chất lượng sơ bộ

| Kiểm tra | Kết quả |
|---|---:|
| Bản ghi trùng hoàn toàn | 0 |
| `instant` trùng | 0 |
| Timestamp trùng | 0 |
| Timestamp bị thiếu trong dải giờ liên tục | 165 |
| Tổng giờ kỳ vọng trên lưới lịch naive | 17.544 |
| Tỷ lệ giờ bị khuyết | 0,940492% |
| Timestamp không hợp lệ | 0 |
| Giá trị ngoài miền đã kiểm tra | 0 |

165 giờ vắng mặt là vấn đề cần liệt kê để xem xét ở Bước 3. Không mặc định các giờ đó có `cnt = 0`, không chèn dòng và không nội suy ở Bước 2.

## 6. Khung nhận xét nhóm tự hoàn thiện

- [ ] Giải thích vì sao 17.379 nhỏ hơn số giờ lịch đầy đủ trong hai năm.
- [ ] Liệt kê/nhóm các khoảng giờ thiếu sau khi hàm timestamp hoàn tất; chưa đề xuất xử lý nếu chưa điều tra nguyên nhân.
- [ ] Nhận xét hình dạng phân bố `cnt` dựa trên thống kê, nhưng chưa vẽ EDA chuyên sâu.
- [ ] Phân biệt biến định lượng, phân loại, định danh và thời gian.
- [ ] Giải thích vì sao trung bình của `season`, `weekday`, `weathersit` không có ý nghĩa vật lý.
- [ ] Xác nhận các miền phân loại thực tế so với README và ghi mọi giá trị lạ vào báo cáo JSON.
- [ ] Giải thích bằng lời của nhóm vì sao `casual`/`registered` gây leakage.

## 7. Tệp kết quả chính thức

- `outputs/data_understanding/column_summary.csv`: đã tạo từ 17.379 dòng thực tế.
- `outputs/data_understanding/descriptive_statistics.csv`: đã tạo từ các cột số; mã phân loại được gắn nhãn để tránh diễn giải trung bình như đại lượng vật lý.
- `outputs/data_understanding/data_quality_report.json`: JSON UTF-8 hợp lệ, không NaN/Infinity; chứa danh sách 165 giờ thiếu và các khoảng liên tiếp.

`python -m src.data_inspection` chạy thành công; `python -m pytest -v` đạt 11/11 test. Chỉ đề xuất đánh dấu Bước 2 hoàn tất sau khi nhóm tự viết nhận xét, giải thích được mã và xác nhận nghiệm thu.

## 8. Các khác biệt và giới hạn phải giữ trong báo cáo

- Tệp thực tế và README có 17.379 dòng, trong khi một metadata trên trang UCI hiện tại hiển thị 17.389.
- README cục bộ và metadata UCI hiện tại khác nhau về ánh xạ `season` và công thức chuẩn hóa `temp`/`atemp`; chưa chuyển ngược sang Celsius.
- Ánh xạ `weekday` 0=Chủ nhật đến 6=Thứ bảy được kiểm tra thực nghiệm từ `dteday`, không được README mô tả chi tiết.
- `casual` và `registered` tạo trực tiếp `cnt`, vì vậy là leakage nếu dùng làm đầu vào.
- Chưa đủ dữ liệu thuê theo giờ đã xác minh cho TP.HCM; UCI 2011–2012 không tự bảo đảm dự báo thực tế 2026–2028.

