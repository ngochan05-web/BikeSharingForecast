# Nghiệm thu kỹ thuật đánh giá cuối cùng — Bước 7G.6

## Phạm vi

Bước 7G.6 kiểm tra các hồ sơ và artifact đã lưu từ 7G.1–7G.5. Module nghiệm thu không đọc lại dataset nguồn, không nạp model đã fit và không gọi `fit` hoặc `predict`. Metric được tính lại từ actual đã lưu và frozen predictions, ghép theo `row_identifier` cùng `timestamp`.

Mô hình đã khóa là **Random Forest Reference**, với configuration fingerprint `f3a6f7586176fdd5dc6d85d24484268e0f31c3598619c16d32760eefa90d5210`. Development có 13.915 dòng; Final Test có 3.464 giờ quan sát từ 2012-08-08 đến 2012-12-31. Có 40 giờ thiếu tự nhiên và không nội suy.

## Kết quả kiểm tra độc lập

| Phương pháp | MAE | RMSE | R² | Số mẫu |
|---|---:|---:|---:|---:|
| Global Mean | 174.722257 | 232.142978 | -0.110865 | 3.464 |
| Hourly Mean | 113.450937 | 166.990418 | 0.425178 | 3.464 |
| Hour × Workingday Mean | 101.181910 | 144.516371 | 0.569489 | 3.464 |
| Random Forest Reference | 86.259093 | 123.083460 | 0.687716 | 3.464 |

Ngưỡng giảm MAE 20% so với Hourly Mean, tính từ các actual/prediction đã lưu, là 90.760750. Random Forest Reference có MAE thấp hơn ngưỡng 4.501657, tương ứng giảm 23.967933% so với Hourly Mean. Đây là kết quả trên các giờ Test quan sát được; không biểu thị độ chính xác 100%, nghiệm thu học thuật hay mức sẵn sàng vận hành.

Tám dòng metric raw/clipped được tính lại bằng `src.metrics`; sai khác lớn nhất so với bảng đã lưu là 0. Prediction freeze có 13.856 identity (4 phương pháp × 3.464 dòng), được đối chiếu bằng row ID và timestamp. Residual được xác minh theo `actual - clipped_prediction`; clipping theo `max(0, raw_prediction)`.

## Execution và reporting

Trong 7G.3 có 4 research fit, 0 predict, 0 retry và 4 checkpoint. Trong 7G.4 có 0 fit, 4 research predict, 0 retry và 4 prediction checkpoint. Các bước 7G.1, 7G.2 (synthetic), 7G.5 và 7G.6 không thêm research fit/predict. Tổng accounting nghiên cứu của 7G là 4 fit và 4 predict. Acceptance chỉ kiểm tra hash các model artifact; không deserialize chúng.

Manifest reporting 7G.5 có 59 đường dẫn vật lý duy nhất: 26 CSV, 5 JSON và 28 PNG; đường dẫn, kích thước và SHA-256 đều khớp. Toàn bộ 28 PNG được mở riêng ở kích thước đầy đủ và ghi vào `final_evaluation_visual_acceptance.csv`; checksum và metadata 300 DPI khớp manifest. Notebook 07 có 16 cell, gồm 7 code cell đã chạy thành công, không có error output; bằng chứng đã lưu được kiểm tra mà không chạy lại notebook.

Observation register giữ trống các trường diễn giải và reviewer của sinh viên, với academic review ở trạng thái PENDING.

## Test và bảo toàn

`tests/test_final_evaluation_acceptance.py` bổ sung 10 pytest items dùng synthetic fixtures. Tổng suite có 811 passed, 0 failed, 0 skipped; toàn bộ 801 node ID trước đó được giữ nguyên. `pip check` báo `No broken requirements found`.

Protected SHA-256 inventory trước/sau được lưu riêng trong `outputs/verification/`. Các mục trước đây không có historical before digest và hồ sơ temporary log Gradient Boosting vẫn được giữ là PENDING không chặn. File temporary còn tồn tại tại `outputs/cross_validation/gradient_boosting/tuning/.gradient_boosting_tuning_execution_log.json.tmp`; audit 7E.5.1 ghi nhận đây là JSON hợp lệ của attempt RUNNING có 91 cặp đã hoàn tất, được bao phủ bởi execution log hoàn chỉnh sau đó. Không khẳng định nguyên nhân trực tiếp của PermissionError.

## Trạng thái và giới hạn

Acceptance kỹ thuật: **đạt** — 37 PASS, 0 FAIL, 2 PENDING không chặn. Handoff Bước 8 chỉ mở khâu chuẩn bị phân tích sai số.

- `academic_acceptance=false`
- `operational_readiness=false`
- Không thực hiện Bước 8 trong 7G.6.

Kết quả chỉ mô tả Capital Bikeshare tại Washington, D.C. giai đoạn 2011–2012 và 3.464 giờ Test quan sát. Thời tiết quan sát lịch sử không phải weather forecast. Đánh giá fixed-origin 24 giờ, gap 0 theo giả định label availability, lựa chọn trên các fold CV và việc outer validation từng được xem ở Bước 6 đều giới hạn diễn giải. R² không phải accuracy; impurity-based feature importance không phải bằng chứng nhân quả. Chưa xác thực khả năng áp dụng tại TP.HCM, giai đoạn 2026–2028 hoặc điều phối theo station.

Nhóm vẫn cần tự xem xét các kết quả, hoàn thiện nhận định học thuật và giải thích mã nguồn theo yêu cầu môn học.
