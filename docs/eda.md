# Bước 4 - Khám phá và trực quan hóa dữ liệu

> Trạng thái: **phần A-D hoàn thành kỹ thuật; phần E chưa triển khai**. Nhóm chưa xác nhận các nhận định nghiên cứu.

Phần B sử dụng riêng 10.437 bản ghi train và đã tạo 4 PNG cùng 6 bảng CSV. Các hàm tổng hợp, vẽ biểu đồ và kiểm thử do Codex hỗ trợ triển khai theo yêu cầu; nhóm phải đọc hiểu mã, kiểm tra hình và tự viết nhận định.

## 1. Mục tiêu

Khám phá quy luật nhu cầu theo thời gian, lịch và thời tiết trên phạm vi train dự kiến; tạo ít nhất 5 và hướng tới 12 biểu đồ có nhãn, bằng chứng thống kê và nhận định do nhóm xác nhận.

## 2. Dữ liệu và phạm vi EDA

- Nguồn: `data/processed/hour_cleaned.csv`, đọc với `parse_dates=["dteday", "timestamp"]`.
- Toàn bộ cleaned data: 17.379 dòng × 18 cột.
- Mốc được chọn bằng cumulative row count gần 60% và 80% nhất tại ranh giới ngày.
- Không shuffle, không dùng `cnt` để chọn mốc và không chia cùng một ngày sang nhiều vùng.

| Vùng | Thời gian | Dòng | Tỷ lệ thực tế |
|---|---|---:|---:|
| Train / phạm vi EDA | 2011-01-01 00:00 → 2012-03-15 23:00 | 10.437 | 60,0552% |
| Validation | 2012-03-16 00:00 → 2012-08-07 23:00 | 3.478 | 20,0127% |
| Test | 2012-08-08 00:00 → 2012-12-31 23:00 | 3.464 | 19,9321% |

Chỉ 10.437 dòng train dự kiến được dùng để khám phá `cnt` và tạo biểu đồ. Đây chưa phải thao tác xuất `X_train`/`X_test` hay huấn luyện.

## 3. Kiểm tra đầu vào

Hàm `validate_eda_input()` kiểm tra schema 18 cột, datetime, thứ tự timestamp, null, duplicate timestamp, miền giá trị và `cnt = casual + registered`. Nếu phát hiện vấn đề mới, EDA dừng để nhóm quyết định.

## 4. Danh sách biểu đồ dự kiến

1. Phân bố `cnt`.
2. Nhu cầu theo thời gian.
3. Nhu cầu trung bình theo giờ.
4. Heatmap giờ-thứ.
5. Nhu cầu theo mã season.
6. Nhu cầu theo `weathersit`.
7. `temp` và nhu cầu.
8. `hum` và nhu cầu.
9. `windspeed` và nhu cầu.
10. So sánh theo giờ giữa ngày làm việc/không làm việc.
11. Nhu cầu theo ngày lễ.
12. Ma trận tương quan định lượng.

## 5. Quy chuẩn

- Matplotlib/Seaborn, nền trắng, navy/xanh dương chủ đạo, không 3D.
- PNG 300 dpi, `bbox_inches="tight"`, đóng figure sau khi lưu.
- Nhãn tiếng Việt, đơn vị, nguồn và phạm vi train rõ ràng.
- Season dùng tên trung tính Season 1-4 cho đến khi giải quyết khác biệt nguồn.
- `temp`/`atemp` giữ dạng chuẩn hóa, không gắn °C.
- Ô heatmap không có quan sát giữ NaN, không điền 0.
- Tương quan không được diễn giải thành nhân quả.

## 6. Kết quả kỹ thuật Phần B

- `cnt` train: count 10.437; mean 145,0121; median 111; std 134,8838; Q1 32; Q3 213; IQR 181; skewness 1,1575.
- Có 440 ngày lịch, 15 tháng và 123 giờ thiếu trong phạm vi train; các giờ thiếu không được gán `cnt=0`.
- Tháng 03/2012 là tháng chưa đầy đủ do phạm vi train kết thúc ngày 15/03; expected hours chỉ tính trong phạm vi này.
- Mean theo giờ cao nhất ở 17h (353,2523), thấp nhất ở 4h (5,0902). Top 3: 17h, 18h, 8h.
- Ánh xạ weekday khớp thực nghiệm với quy ước UCI 0=Chủ nhật, 6=Thứ bảy.
- Heatmap có 7×24 ô, tổng count 10.437. Ô mean cao nhất: weekday 2, 17h, mean 427,5238, count 63.
- Đã kiểm tra trực quan 4 PNG: tiếng Việt, nhãn, nguồn, phạm vi và bố cục hiển thị đầy đủ.

Các số trên là bằng chứng tính toán, không thay cho nhận định của nhóm.

## 7. Kết quả kỹ thuật Phần C

- Season dùng nhãn trung tính mã 1-4 vì metadata còn khác biệt. Đối chiếu tháng cho thấy mã 1 tập trung tháng 12-3; mã 2 tháng 3-6; mã 3 tháng 6-9; mã 4 tháng 9-12, nhưng nhóm vẫn cần xác nhận tên mùa theo provenance đã chọn.
- Mean `cnt` theo season mã 1-4 lần lượt: 108,9088; 157,6559; 187,3438; 152,8290. Count cộng lại bằng 10.437.
- Count theo weathersit mã 1-4: 6.833; 2.670; 931; 3. Mã 4 được cảnh báo là nhóm rất hiếm, không bị loại.
- Pearson/Spearman với `cnt`: `temp` 0,4094/0,4139; `atemp` 0,4055/0,4105; `hum` -0,2868/-0,3199; `windspeed` 0,0932/0,1246. Mỗi phép tính dùng 10.437 cặp hợp lệ.
- Các scatter giữ dữ liệu chuẩn hóa và toàn bộ quan sát. Đường cam là mean theo 10 khoảng đều, không phải hồi quy.
- Đã kiểm tra trực quan PNG 05-09; đã sửa lề dưới hai biểu đồ cột để nhãn không chồng dòng nguồn.

Đây là mô tả bằng chứng, không phải kết luận nhân quả hoặc quyết định đặc trưng.

## 8. Kết quả kỹ thuật Phần D

- Quy ước weekday/workingday/holiday khớp dữ liệu: 0 sai lệch weekday, 0 sai lệch workingday, 0 xung đột holiday=1 và workingday=1.
- Workingday=0: 3.307 giờ, 139 ngày, mean 138,7747; workingday=1: 7.130 giờ, 301 ngày, mean 147,9050.
- Top giờ workingday=0: 13h, 14h, 15h; workingday=1: 17h, 18h, 8h. Đây chỉ là bằng chứng cho giả thuyết, chưa tạo đặc trưng rush-hour.
- Holiday=0: 10.128 giờ/427 ngày, coverage 98,8290%, mean 145,7436. Holiday=1: 309 giờ/13 ngày, coverage 99,0385%, mean 121,0356.
- `temp` và `atemp` có Pearson 0,9920 và Spearman 0,9939; đây là cặp đầu vào duy nhất vượt ngưỡng mô tả |r|≥0,8.
- Ma trận chính không chứa `casual`, `registered`, ID hoặc mã phân loại. Đã kiểm tra trực quan PNG 10-12 và sửa bố cục heatmap.

## 9. Phân công phần nhóm phải hoàn thiện

- Nhóm B: thống kê/biểu đồ 01-04.
- Nhóm C: thống kê/biểu đồ 05-09.
- Nhóm D: thống kê/biểu đồ 10-12.
- Nhóm E: xuất bảng/báo cáo, viết `student_observation`, kiểm tra từng PNG.

Mỗi nhận định phải trả lời: quan sát, số liệu chứng minh, giới hạn và gợi ý cần xem xét ở Bước 5. Không tự động lựa chọn hoặc tạo đặc trưng.

## 9. Kết quả kỹ thuật Phần E

- Đã tạo `eda_observations.csv` gồm 12 dòng, một dòng cho mỗi biểu đồ; bằng chứng được đọc từ các bảng thực tế. Cột `student_observation` được để trống và trạng thái là `pending_student_review`.
- Đã tạo `feature_evidence.csv` gồm đặc trưng gốc, ứng viên dẫn xuất và các cột phải loại khỏi đầu vào. Đây chỉ là bằng chứng cho Bước 5, chưa tạo đặc trưng, X/y, encoding hoặc scaling.
- Đã tạo `eda_report.json` bằng JSON nghiêm ngặt, dùng `null` cho giá trị không xác định và đường dẫn tương đối.
- Cơ chế chạy lại hợp nhất theo khóa ổn định, bảo toàn `student_observation`, `student_decision` và đánh dấu cần review nếu bằng chứng thay đổi.
- Lần kiểm tra cuối: 52/52 test passed; notebook 34 cell, 14/14 code cell thực thi, 0 lỗi; đã xem trực tiếp 12/12 PNG và sửa khoảng lề trên của biểu đồ 06, 09.
- `cnt`, `casual`, `registered` và `instant` không được đề xuất làm đầu vào; `yr` không phù hợp để ngoại suy trực tiếp sang 2026–2028.
- Biến lịch chỉ khả dụng khi lịch Washington D.C. phù hợp; biến thời tiết tương lai cần forecast hoặc kịch bản, không được coi thời tiết quan sát tương lai là đã biết.

Hoàn thành kỹ thuật không đồng nghĩa hoàn thành học thuật. Nhóm phải viết nhận định, quyết định ứng viên và nghiệm thu trước khi chuyển Bước 5.

## 10. Checklist hiện tại

- [x] Kiểm tra cleaned data.
- [x] Xác định ranh giới ngày tái lập được.
- [x] Chọn train làm phạm vi EDA.
- [x] Tạo `eda_scope.json`.
- [x] Tạo module, test và notebook khung.
- [x] Toàn bộ 34 test hiện tại passed.
- [x] Hoàn thiện kỹ thuật thống kê và biểu đồ 01-04.
- [x] Kiểm tra trực quan PNG 01-04.
- [x] Hoàn thiện kỹ thuật thống kê và biểu đồ 05-09.
- [x] Kiểm tra trực quan PNG 05-09.
- [ ] Nhóm hoàn thiện biểu đồ 05-12.
- [ ] Nhóm viết ít nhất một nhận định/biểu đồ.
- [ ] Kiểm tra trực quan từng PNG.
- [x] Tạo `eda_report.json`, observations và feature evidence từ kết quả thật.
- [x] Kiểm tra nhất quán count, mean có trọng số và ma trận tương quan.
- [x] Bổ sung Phần E vào notebook.
- [ ] Nhóm nghiệm thu Bước 4.

