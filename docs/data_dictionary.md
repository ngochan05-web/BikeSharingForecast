# Data Dictionary — `hour.csv`

> Nguồn chính: `data/raw/Readme.txt`, đối chiếu schema thực tế bằng Pandas và trang UCI ngày 2026-11-27. “Khả dụng” được xét cho dự báo 24 giờ tiếp theo.

| Cột | Ý nghĩa tiếng Việt | Dtype thực tế | Nhóm / đơn vị | Miền/mã theo tài liệu | Vai trò dự kiến | Leakage / khả dụng khi dự báo |
|---|---|---|---|---|---|---|
| `instant` | Chỉ số bản ghi | int64 | Định danh; không đơn vị | Số nguyên dương | Loại khỏi mô hình | Không leakage trực tiếp nhưng chỉ là ID; không mang ý nghĩa dự báo |
| `dteday` | Ngày | str khi `read_csv`; chuyển tạm sang datetime để kiểm tra | Thời gian; ngày | Ngày hợp lệ | Tạo thông tin lịch có kiểm soát | Lịch tương lai biết trước |
| `season` | Mùa | int64 | Phân loại | README cục bộ: 1 xuân, 2 hè, 3 thu, 4 đông | Đầu vào phân loại | Biết từ lịch; xem cảnh báo xung đột nguồn bên dưới |
| `yr` | Năm mã hóa | int64 | Phân loại | 0:2011, 1:2012 | Cân nhắc xu hướng; không dùng như năm tổng quát nếu chưa thiết kế | Biết trước nhưng mã chỉ có ý nghĩa trong tập cũ |
| `mnth` | Tháng | int64 | Phân loại/thời gian | 1–12 | Đầu vào lịch | Biết trước |
| `hr` | Giờ trong ngày | int64 | Phân loại/thời gian; giờ | 0–23 | Đầu vào quan trọng | Biết trước |
| `holiday` | Có phải ngày lễ | int64 | Nhị phân | 0/1; README nêu lịch D.C. | Đầu vào lịch | Biết trước nếu có lịch lễ đúng phạm vi |
| `weekday` | Thứ trong tuần | int64 | Phân loại | README không nêu ánh xạ; đối chiếu ngày thực tế cho thấy 0=Chủ nhật,…,6=Thứ bảy | Đầu vào lịch | Biết trước; ánh xạ là xác minh thực nghiệm, nhóm cần ghi rõ |
| `workingday` | Ngày làm việc | int64 | Nhị phân | 1 nếu không phải cuối tuần/ngày lễ, ngược lại 0 | Đầu vào lịch | Biết trước nếu quy tắc/lịch lễ có sẵn |
| `weathersit` | Nhóm tình trạng thời tiết | int64 | Phân loại | 1: quang/ít mây; 2: sương/mây; 3: tuyết nhẹ/mưa nhẹ…; 4: mưa lớn/băng/tuyết+sương | Đầu vào thời tiết | Backtest có quan sát; vận hành phải dùng dự báo. Không phải lượng mưa mm |
| `temp` | Nhiệt độ chuẩn hóa | float64 | Định lượng chuẩn hóa | Thường 0–1 trong dữ liệu; công thức nguồn đang xung đột | Đầu vào thời tiết | Backtest quan sát; vận hành dùng dự báo; chưa chuyển ngược |
| `atemp` | Nhiệt độ cảm nhận chuẩn hóa | float64 | Định lượng chuẩn hóa | Thường 0–1; công thức nguồn đang xung đột | Đầu vào thời tiết | Như `temp`; cân nhắc đa cộng tuyến ở bước sau |
| `hum` | Độ ẩm chuẩn hóa | float64 | Định lượng; tỷ lệ | README: chia cho 100 | Đầu vào thời tiết | Backtest quan sát; vận hành dùng dự báo |
| `windspeed` | Tốc độ gió chuẩn hóa | float64 | Định lượng chuẩn hóa | README: chia cho 67; đơn vị gốc không được README cục bộ nêu rõ | Đầu vào thời tiết | Backtest quan sát; vận hành dùng dự báo |
| `casual` | Số lượt của người dùng vãng lai | int64 | Định lượng; lượt/giờ | Số nguyên không âm | Không dùng làm đầu vào | Leakage trực tiếp vì là thành phần của `cnt`; chỉ biết sau khi thuê xảy ra |
| `registered` | Số lượt của thành viên đăng ký | int64 | Định lượng; lượt/giờ | Số nguyên không âm | Không dùng làm đầu vào | Leakage trực tiếp vì là thành phần của `cnt`; chỉ biết sau khi thuê xảy ra |
| `cnt` | Tổng lượt thuê | int64 | Mục tiêu; lượt/giờ | `casual + registered`, số nguyên không âm | Biến mục tiêu | Không phải đầu vào |

## Cảnh báo nguồn

- `season`: dùng ánh xạ của `Readme.txt` đi cùng chính các tệp CSV cho đến khi nhóm giải quyết sự khác biệt với trang UCI hiện tại.
- `weekday`: README không ghi ánh xạ. Ánh xạ 0=Chủ nhật đến 6=Thứ bảy được suy ra bằng cách đối chiếu `dteday`; cần ghi đây là kiểm tra thực nghiệm, không phải câu chữ trong README.
- `temp` và `atemp`: không tự suy ra nhiệt độ Celsius. README cục bộ mô tả phép chia, trong khi trang UCI hiện tại mô tả min–max với ngưỡng khác. Phải giải quyết provenance/phiên bản trước khi chuyển ngược.
- `weathersit` là nhãn tình trạng tổng hợp, không phải lượng mưa định lượng.

