# Chuẩn bị trang Dự đoán nhu cầu — Bước 9F.1

## Mục tiêu và phạm vi

Bước 9F.1 hoàn thiện trang nhập và kiểm tra request cho BikeFlow AI. Trang không nạp fitted model và không thực hiện prediction. Preview được tạo từ giá trị do người dùng nhập, không phải prediction result.

## Kiến trúc và contract

`bikeflow_app/pages/demand_prediction.py` chuyển đến `bikeflow_app/ui/demand_prediction_view.py`. UI dùng canonical input contract qua strict contract loader, đọc cấu hình và Final Test metrics từ Model Evaluation allowlist đã được duyệt, và tái sử dụng `InputValidator`, `PredictionService`, `PredictionOutputService` cùng `CsvExportService`. Adapter thuần `PredictionRequestService` chỉ biến ngày/giờ và giá trị lịch/weather tường minh thành raw DataFrame và metadata.

Raw model input gồm đúng 11 cột theo thứ tự canonical. Timestamp, forecast origin, scenario, giả định và row identity được giữ ở metadata ngoài DataFrame. 18 parent features và 114 transformed features do pipeline đã fit sở hữu; người dùng không nhập chúng.

## Lịch và thời tiết

Ngày cung cấp tháng và weekday theo Sunday=0. Season không được suy ra từ ngày; người dùng phải chọn mã tường minh. Holiday và workingday cũng cần nhập tường minh, không tra cứu lịch ngoài hoặc tự suy diễn ngày lễ Washington. Fixed-origin 24 giờ bắt đầu lúc 00:00, có timestamp theo giờ từ 00 đến 23 và cùng một origin.

Weather input giữ nguyên thang normalized theo nguồn. UI không đổi sang Celsius, phần trăm độ ẩm hoặc đơn vị vận tốc gió. Chế độ 24 giờ yêu cầu đủ năm weather fields cho từng giờ; không tự lặp hoặc tạo weather forecast. Scenario và assumption labels cần được ghi rõ.

## Validation và preview

`InputValidator` kiểm tra required/extra fields, kiểu số, giá trị hữu hạn, domain và thứ tự 11 cột. Adapter kiểm tra timestamp, tháng, giờ, Sunday=0, tính liên tục 24 giờ, forecast origin và metadata. Input không hợp lệ bị từ chối, không impute hoặc clip. Preview trình bày feature frame cùng metadata tách biệt và nêu rõ trạng thái `VALIDATED_PREVIEW_ONLY`.

## Authorization và kết quả

Model loading và demo prediction vẫn không được cấp quyền trong 9F.1. Nút prediction và CSV bị khóa; backend `PredictionService` vẫn gọi authorization guard trước predictor. Kiểm thử dùng fake predictor riêng trong pytest, không phải fallback của ứng dụng. Khu vực kết quả ở trạng thái trống, không tái sử dụng demo result lịch sử. Export service hiện có chỉ được kiểm thử bằng synthetic result; UI không export khi chưa có prediction result hợp lệ.

## Hạn chế nghiên cứu

Mô hình được xây dựng từ dữ liệu Washington D.C. 2011–2012. Chưa xác minh chuyển giao sang TP. Hồ Chí Minh hoặc dự báo vận hành 2026–2028. Đầu vào weather do người dùng giả định không phải dự báo đã xác minh. Target là tổng lượt thuê theo giờ, không phải số xe trong kho hay nhu cầu từng trạm; chưa có prediction interval được hiệu chỉnh.

## Kiểm thử và xác minh

Kiểm thử synthetic bao gồm adapter lịch, Sunday=0, shape (1, 11)/(24, 11), domain/missing input, metadata, predictor giả, guard từ chối, clipping, CSV round-trip, precision và formula injection. AppTest chạy từ entry point thật, mở trang Demand Prediction, chuyển chế độ và xác nhận prediction/export vẫn khóa.

Kết quả full pytest, pip check, phiên bản dependency, runtime startup, SHA và node ID được lưu trong `outputs/application/demand_prediction/preparation/` và `outputs/verification/`. Các browser screenshots/viewport chưa được xem là đạt nếu không có browser evidence trực tiếp.

## Handoff 9F.2

Handoff 9F.2 chỉ mở bước review authorization cho single-hour request nếu mandatory technical checks đạt. Nó không cấp quyền model loading, prediction, dataset access, scenario forecasting hay operational use. Academic acceptance và operational readiness tiếp tục `false`; nhóm cần kiểm chứng, hiểu code và hoàn thiện phần diễn giải của mình.
