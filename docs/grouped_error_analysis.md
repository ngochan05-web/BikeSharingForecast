# Bước 8C — Phân tích sai số theo thời gian và môi trường

## Phạm vi

Bước này dùng bốn phương pháp đã khóa trong artifact 8B: Global Mean, Hourly Mean, Hour × Workingday Mean và Random Forest Reference. Phân tích là mô tả hậu nghiệm trên 3.464 giờ Test có quan sát từ 2012-08-08 đến 2012-12-31. Không có giờ thiếu nào được nội suy; 40 giờ thiếu tự nhiên được giữ là thiếu.

Residual tiếp tục được định nghĩa là `actual - clipped_prediction`: giá trị dương là dự đoán thiếu, giá trị âm là dự đoán thừa. Các bảng nhóm có số mẫu và cảnh báo khi `n < 30`. Nhóm không có quan sát không được gán metric bằng 0.

## Metadata và provenance

Nhóm đã cho phép metadata-only access giới hạn trên `data/processed/hour_cleaned.csv`. Bộ đọc chỉ yêu cầu `instant`, `dteday`, `season`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`; target `cnt`, `casual`, `registered` không nằm trong `usecols`. CSV được quét theo chunk: 17.379 dòng vật lý đã quét, 3.464 hàng metadata được giữ lại. Ghép dùng `row_identifier + timestamp`, không ghép theo vị trí. Quyền metadata được đóng sau lần chạy và được ghi trong execution log.

Actual, prediction và residual chỉ đọc từ `outputs/error_analysis/residual/residual_analysis_records.csv`. Phép ghép giữ nguyên các trường này. Không có research fit, research predict, refit hay tuning.

## Các bảng và biểu đồ

Artifact gồm metric theo hour, weekday, workingday, weekend, holiday, peak group, day period, month, season code, weather code, forecast hour và các tương tác hour × weekday / hour × workingday; so sánh baseline theo nhóm; quan hệ mô tả với các biến môi trường normalized; đóng góp residual dương; các trường hợp sai số lớn đã ghép metadata; và coverage ngày/tháng trên giờ quan sát.

Các quan hệ Pearson/Spearman chỉ là mô tả, không phải bằng chứng nhân quả hay kiểm định thống kê. Environmental bins không được áp dụng vì chưa có xác nhận riêng về ranh giới bins; các biến được giữ liên tục. Season và weather vẫn là mã số, không tự gán nhãn ngữ nghĩa. Giá trị normalized không được đổi thành đơn vị vật lý.

Biểu đồ mới ở `outputs/error_analysis/grouped/figures/` dùng dữ liệu artifact nhóm, nền trắng, 300 DPI. Contact sheet và figure manifest hỗ trợ visual review. Tổng ngày/tháng chỉ tính trên giờ quan sát; tháng 8/2012 là tháng một phần trong Test.

## Hạn chế và trạng thái học thuật

Dữ liệu là Capital Bikeshare tại Washington D.C. giai đoạn 2011–2012. Observed historical weather không tương đương weather forecast tại forecast origin. Phân tích Test là hậu nghiệm và không được dùng để chọn lại mô hình, tuning, thay đổi đặc trưng hay split. Kết quả không xác nhận hiệu quả tại TP.HCM hoặc giai đoạn 2026–2028, cũng không đủ để lập kế hoạch điều phối theo từng trạm. `academic_acceptance=false`, `operational_readiness=false`; nhóm cần tự viết và rà soát diễn giải học thuật.

## Chạy lại phần báo cáo

`python -m src.grouped_error_analysis` chỉ in trạng thái. Phân tích metadata-only có chủ đích được gọi bằng `python -m src.grouped_error_analysis --run-grouped-analysis`; lệnh này không fit hoặc predict mô hình. Notebook 08 chỉ đọc artifact đã lưu và không đọc lại dataset nguồn.

## Kiểm tra kỹ thuật và bàn giao

Notebook 08 có 27 cell, trong đó 13/13 code cell chạy thành công; 15 biểu đồ được mở xem riêng và kiểm tra lại checksum, định dạng PNG cùng độ phân giải 300 DPI. Bộ kiểm thử có 862 node ID, giữ đủ 848 node ID trước Bước 8C và thêm 14 node ID. Toàn bộ 52 kiểm tra phân vùng và 12 kiểm tra nghiệm thu đều PASS; toàn bộ suite có 862 passed, 0 failed, 0 skipped; `pip check` sạch. Không phát sinh fit, predict, refit hoặc tuning.

Hai tồn đọng provenance lịch sử từ Bước 7 được giữ nguyên: thiếu historical before-digests cho SHA của Bước 7F; và provenance của temporary log Gradient Boosting còn PENDING vì chưa xác định chính xác liên kết tới attempt lỗi. Cả hai không được xem là kết quả nghiên cứu hoàn tất. Nhóm vẫn cần tự viết diễn giải học thuật; `academic_acceptance=false` và `operational_readiness=false`.
