# Trang Dữ liệu — Bước 9D.2

## Mục tiêu và ranh giới

Trang Dữ liệu tích hợp các báo cáo đã lưu từ Bước 2, 3, 5 và metadata mô hình cuối. Trang không mở `hour.csv`, `day.csv`, `hour_cleaned.csv` hoặc membership rows; không tính lại thống kê, không chạy cleaning/EDA/feature engineering/preprocessing, không nạp mô hình và không dự đoán.

## Kiến trúc và nguồn

- `bikeflow_app/pages/dataset.py` là adapter của page registry hiện có.
- `bikeflow_app/ui/dataset_view.py` dựng giao diện và các bảng/biểu đồ từ summary đã xác minh.
- `bikeflow_app/services/dataset_service.py` chỉ đọc allowlist 17 JSON/CSV/tài liệu; đường dẫn được khóa trong source, kiểm tra path traversal/symlink escape, kích thước, SHA-256 và schema.
- `outputs/application/dataset/dataset_data_contract.json` và `dataset_artifact_source_registry.csv` ghi path tương đối, bước nghiên cứu, statistical scope, schema và digest nguồn. Digest tham chiếu snapshot bảo vệ 9D.1; dataset raw/processed không nằm trong allowlist.

Không có cache. Mỗi lần render xác minh lại snapshot và nguồn summary. Nếu nguồn thiếu, đổi checksum hoặc sai schema, trang hiển thị lỗi và không dùng số liệu dự phòng.

## Nội dung trang

- Nguồn UCI và metadata citation lấy từ `docs/data_sources.md`; hyperlink chỉ mở khi người dùng chủ động chọn, ứng dụng không gửi HTTP request.
- Data dictionary lấy từ tài liệu đã lưu, bổ sung `timestamp` theo báo cáo cleaning và gắn vai trò raw input, target, metadata hoặc biến loại khỏi schema cuối. Bộ tìm kiếm/lọc chỉ áp dụng lên bảng này.
- Column summary và descriptive statistics là báo cáo full observed dataset ở Bước 2; không trình bày như train-only EDA. Bộ chọn biến chỉ lọc bảng đã lưu.
- Chất lượng hiển thị trạng thái PASS/FAIL/PENDING/OBSERVED từ các báo cáo. `missing values=0` được trình bày riêng với 165 timestamp giờ thiếu trên naive timeline; giờ thiếu không được xem là demand bằng 0.
- Cleaning decisions và IQR candidate summary được trình bày nguyên trạng. Outlier candidate không đồng nghĩa lỗi, không xóa dữ liệu; các nhóm có thể chồng lấn.
- Feature page tách schema lịch sử Bước 5 (20 parent features) khỏi schema cuối (11 raw + 7 derived = 18 parent; 114 transformed theo fitted metadata). Raw order/domain lấy từ canonical input contract. Không tính feature value hoặc chạy transform.
- Temporal split dùng summary đã lưu, không chia lại dữ liệu hoặc đọc row membership.

## Ranh giới diễn giải

`cnt` là target và `casual`, `registered` bị loại khỏi đầu vào vì `cnt = casual + registered`; `instant` là identifier; `yr` bị loại theo schema đã khóa; `dteday`/`timestamp` là metadata thời gian. Đây là các kiểm soát đã ghi nhận, không phải tuyên bố rằng mọi rủi ro leakage đều đã loại trừ.

Schema lịch sử Step 5 có `is_rush_hour` và `is_nonworking_peak`; chúng không thuộc schema CV-compatible cuối. Tree preprocessing dùng OneHotEncoder với `handle_unknown=ignore`, categorical encoder giữ drop policy theo contract, numeric/binary passthrough; 114 là số transformed feature đã lưu, không phải số input người dùng nhập. Linear Regression StandardScaler không thuộc pipeline Random Forest cuối.

Trang nêu rõ giới hạn dữ liệu lịch sử Washington D.C. 2011–2012, giờ thiếu, metadata season/weather còn bất nhất, weather observed không phải forecast, không có target theo station, và chưa xác minh chuyển giao sang TP. Hồ Chí Minh hoặc năm 2026–2028. Báo cáo nguồn ghi unresolved difference 17.379/17.389; trang không tải lại nguồn để hòa giải.

## Kiểm thử và vận hành

`tests/test_application_dataset_9d2.py` có 15 regression tests, dùng summary artifact đã lưu cho đường đọc hợp lệ và synthetic files cho checksum/schema/path/nonfinite rejection. AppTest xác nhận page render; full suite đạt 1.032 passed, 0 failed, 0 skipped, giữ nguyên 1.017 node ID trước bước này và thêm 15 node ID. `pip check` sạch.

Browser QA xác nhận trang Dataset render và điều hướng Dataset → Tổng quan hoạt động. Ảnh QA ban đầu cho thấy KPI bị chật ở viewport trình duyệt quan sát; bố cục đã chuyển sang 3+2 thẻ và được xem lại. Screenshot không được lưu vào workspace; ma trận desktop/laptop/tablet/mobile vẫn PENDING. Mismatch pandas runtime 3.1.1 với requirement pin 3.0.6 cũng tiếp tục PENDING và không được sửa trong bước này.

Nguồn 17 summary artifacts đã được kiểm tra theo allowlist/checksum. Dataset files opened/hashed=0; model load/predict/fit/refit/transform=0; external API=0. Acceptance/handoff, inventory test, dependency report, verification tables và manifest nằm trong `outputs/application/dataset/` và `outputs/verification/`. Handoff 9D.3 chỉ mở tích hợp trang Phân tích dữ liệu. Academic acceptance và operational readiness vẫn `false`.

Academic acceptance và operational readiness tiếp tục `false`. Handoff 9D.3 chỉ báo sẵn sàng tích hợp Data Analytics; không cấp quyền truy cập dataset, model loading hoặc prediction.
