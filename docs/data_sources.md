# Nguồn dữ liệu — Bước 2

> Xác minh ngày 2026-11-27. Chỉ khảo sát khả năng tiếp cận; không tải thêm dữ liệu.

## 1. UCI Bike Sharing

| Thuộc tính | Thông tin đã xác minh |
|---|---|
| Tên chính thức | Bike Sharing |
| Người tạo/cung cấp | Hadi Fanaee-T; tệp `Readme.txt` ghi LIAAD, University of Porto / INESC Porto |
| Nơi công bố | UCI Machine Learning Repository |
| Ngày đóng góp | 2013-12-19 theo trang UCI |
| DOI bộ dữ liệu | `10.24432/C5W894` |
| Giấy phép hiện tại | Creative Commons Attribution 4.0 International (CC BY 4.0): được chia sẻ và chuyển thể nếu ghi công phù hợp |
| Phạm vi | Capital Bikeshare, Washington D.C., Hoa Kỳ |
| Thời gian | 2011–2012 |
| Phương pháp | Log thuê xe Capital Bikeshare được tổng hợp theo giờ và ngày; ghép thông tin thời tiết/mùa. `Readme.txt` nêu thời tiết lấy từ Freemeteo. |
| `hour.csv` | Số lượt thuê tổng hợp theo giờ; tệp thực tế có 17.379 bản ghi |
| `day.csv` | Số lượt thuê tổng hợp theo ngày; mô tả đóng gói ghi 731 ngày |

Nguồn chính thức:

- UCI: <https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset>
- DOI dữ liệu: <https://doi.org/10.24432/C5W894>
- Mô tả đi kèm bản dữ liệu: `data/raw/Readme.txt`

### Cách trích dẫn

Trích dẫn bộ dữ liệu theo UCI:

> Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894

`Readme.txt` cũng yêu cầu các công bố sử dụng dữ liệu dẫn bài báo:

> Fanaee-T, H., & Gama, J. (2013). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence*. https://doi.org/10.1007/s13748-013-0040-3

Nhóm cần định dạng lại theo chuẩn trích dẫn giảng viên yêu cầu.

### Điểm không nhất quán cần bảo lưu

Trang UCI hiện tại và `Readme.txt` đóng gói có khác biệt ở nhãn `season` và mô tả chuẩn hóa `temp`/`atemp`. Tài liệu từ bản dữ liệu cục bộ ghi `season` là 1:springer, 2:summer, 3:fall, 4:winter và mô tả phép chia cho 41/50; trang UCI hiện tại hiển thị nhãn mùa khác và công thức min–max. Không chuyển đổi ngược các biến này trước khi nhóm xác định phiên bản/căn cứ sẽ sử dụng và ghi rõ trong báo cáo.

## 2. Capital Bikeshare hiện đại

Trang chính thức: <https://capitalbikeshare.com/system-data>

Kết quả khảo sát:

- Có dữ liệu lịch sử chuyến đi tải theo tháng, từ những chuyến đầu tiên đến dữ liệu gần hiện tại theo mô tả trang.
- Các trường được công bố gồm thời lượng, thời điểm bắt đầu/kết thúc, trạm bắt đầu/kết thúc, mã xe và loại thành viên. Schema có thể thay đổi theo giai đoạn nên phải kiểm tra từng tệp.
- Có thể tổng hợp số lượt theo giờ từ thời điểm bắt đầu, sau khi thống nhất múi giờ, ranh giới địa lý và quy tắc đếm.
- Dữ liệu chuyến đi không tự chứa đầy đủ thời tiết; cần ghép nguồn thời tiết theo timestamp và vị trí, kiểm tra múi giờ và mức độ sẵn có tại thời điểm dự báo.
- Capital Bikeshare còn công bố dữ liệu thời gian thực theo GBFS.
- Dữ liệu chịu Capital Bikeshare Data License Agreement; phải đọc thỏa thuận trước khi tải/sử dụng.
- Khi nối với UCI phải xử lý thay đổi quy mô hệ thống, trạm, vùng phục vụ, schema, loại thành viên và quy tắc lọc chuyến.

## 3. TP. Hồ Chí Minh

Các nguồn đã truy cập để khảo sát:

- Cổng dữ liệu TP.HCM: <https://data.hochiminhcity.gov.vn/>
- Trung tâm Báo chí TP.HCM về thí điểm xe đạp công cộng: <https://ttbc-hcm.gov.vn/thi-diem-hoat-dong-xe-dap-cong-cong-o-trung-tam-tphcm-1008821.html>
- Trung tâm Báo chí TP.HCM về mở rộng dịch vụ: <https://ttbc-hcm.gov.vn/tphcm-mo-rong-dich-vu-xe-dap-cong-cong-tren-5-quan-1008052.html>

Các nguồn xác nhận hệ thống xe đạp công cộng đã được triển khai và có các thống kê tổng hợp như số xe, trạm, tài khoản/lượt sử dụng ở một số thời điểm. Tuy nhiên, trong phạm vi khảo sát này **chưa xác minh được một bộ dữ liệu mở chính thức chứa lịch sử từng lượt hoặc số lượt thuê theo giờ** đủ để huấn luyện và kiểm chứng mô hình tại TP.HCM.

Phân loại hiện trạng nguồn:

- Dữ liệu thuê thực tế theo giờ: chưa tìm thấy bộ mở phù hợp.
- Thống kê tổng hợp: có trong tin/báo cáo chính thức nhưng không thay thế dữ liệu huấn luyện theo giờ.
- Dữ liệu thời tiết: có thể khảo sát nguồn khí tượng ở bước thu thập mở rộng, nhưng không thể thay thế biến mục tiêu thuê xe.
- Dữ liệu mô phỏng: chỉ dùng cho thử nghiệm kỹ thuật nếu ghi nhãn rõ; không được trình bày là dữ liệu vận hành thực.

Kết luận: chưa đủ cơ sở huấn luyện mô hình nhu cầu thực tế cho TP.HCM. Cần làm việc với đơn vị vận hành/cơ quan quản lý để có dữ liệu timestamp, trạm, lượt thuê, trạng thái xe và điều kiện sử dụng hợp pháp.

