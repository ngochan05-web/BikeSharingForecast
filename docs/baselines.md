# Bước 6A — Baseline và hệ thống đánh giá

## Phạm vi

Phần này dùng `hour_cleaned.csv` và các mốc thời gian trong `outputs/eda/eda_scope.json`. Ba phương pháp được fit trên train (10.437 giờ) và đánh giá trên train cùng validation (3.478 giờ). Không dự đoán hoặc tính metric trên test. Không huấn luyện Linear Regression, Random Forest hoặc Gradient Boosting.

Target là `cnt`, tính bằng lượt thuê quan sát trong một giờ. `casual` và `registered` không được đưa vào X. Các giá trị dự đoán được giữ dạng float khi tính metric.

## Ba baseline

1. **Global Mean**: mọi hàng được dự đoán bằng trung bình `cnt` chỉ tính trên train.
2. **Hourly Mean**: dự đoán bằng mean `cnt` của giờ đó trong train. Giờ hợp lệ không có trong tập fit fallback về global mean train.
3. **Hour × Workingday Mean**: dự đoán bằng mean của cặp giờ và `workingday` trong train. Cặp chưa thấy fallback về mean giờ train, sau đó về global mean train nếu cần. `workingday=0` gồm cả ngày lễ và ngày không làm việc; không đồng nghĩa riêng với cuối tuần.

Các hồ sơ nhóm giữ `mean_cnt`, median hoặc standard deviation là chưa xác định nếu nhóm không có quan sát. Cột fallback riêng thể hiện giá trị dự đoán có thể dùng trong trường hợp đó.

## Độ đo

- `MAE = mean(|y - y_hat|)`: sai số tuyệt đối trung bình, diễn giải bằng lượt thuê mỗi giờ; đây là độ đo chính.
- `RMSE = sqrt(mean((y - y_hat)^2))`: nhạy hơn với sai số lớn.
- `R² = 1 - SS_res / SS_tot`: so sánh với dự đoán bằng mean. R² có thể âm; khi chỉ có một quan sát hoặc target hằng, ghi không xác định thay vì thay bằng số giả.
- `improvement_pct = (reference_MAE - candidate_MAE) / reference_MAE * 100`: số dương nghĩa là MAE giảm. Bảng Phần A so sánh các baseline với Global Mean trong cùng split; Hourly Mean vẫn là baseline chính đã được nhóm xác định.

## Kết quả và đầu ra

Chạy bằng terminal tại thư mục gốc:

```powershell
.\.venv\Scripts\python.exe -m src.baselines
```

Module tạo `baseline_metrics.csv`, hai profile, `baseline_improvement.csv`, dự đoán validation có timestamp, sổ nhận định để nhóm bổ sung, 5 PNG và `baseline_report.json` trong `outputs/baselines/`. Khi chạy lại, nội dung `student_observation` và `review_status` được bảo toàn; nếu bằng chứng đổi, trạng thái chuyển về `pending_re_review`.

## Nhận xét và giới hạn

Nhóm cần tự đọc các bảng/đồ thị, giải thích chênh lệch train-validation, nêu giới hạn và xác nhận lựa chọn học thuật. Baseline là tham chiếu theo lịch sử; chúng không mô hình hóa thời tiết hoặc xu hướng dài hạn. Dữ liệu thuộc Washington D.C. năm 2011–2012, có giờ thiếu và không đại diện trực tiếp cho TP. Hồ Chí Minh. Kết quả validation không chứng minh khả năng dự báo 2026–2028. Chưa đánh giá test và chưa có metric mô hình học máy.

Trạng thái nghiệm thu học thuật vẫn chờ nhóm xác nhận.
