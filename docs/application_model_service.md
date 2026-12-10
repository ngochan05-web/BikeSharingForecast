# Application Model Service

## Phạm vi 9B.1

Bước này triển khai các service ứng dụng và chỉ kiểm chứng bằng dữ liệu synthetic. Không nạp hay giải mã fitted research model, không dự đoán bằng model thật, không huấn luyện, và không đọc dataset. Model loading và demo prediction vẫn cần confirmation/authorization riêng.

## Luồng service

`bikeflow_app.contracts.contract_loader` đọc strict JSON từ đường dẫn tin cậy. `InputValidator` kiểm tra đúng 11 raw inputs theo thứ tự canonical; nó từ chối cột thiếu/thừa, trường target/metadata bị cấm, kiểu sai, domain sai và giá trị không hữu hạn. Adapter có thể sắp xếp lại cột một cách tường minh; validator không tự clip hoặc điền giá trị.

`ArtifactService` chỉ đọc artifact đăng ký trong workspace allowlist, kiểm tra SHA-256 và từ chối đường dẫn dataset hoặc path traversal. `ModelArtifactVerifier` kiểm tra model artifact, manifest, sidecar, fingerprints và phiên bản môi trường ở mức metadata/bytes; không deserialize. `AuthorizationGuard` chỉ đọc một record xác nhận cố định. Không có record hợp lệ thì từ chối.

`PredictionService` yêu cầu quyền demo trước khi gọi predictor, kiểm tra request một giờ hoặc 24 giờ từ origin 00:00, rồi truyền ordered raw DataFrame cho model interface. Feature engineering và preprocessing thuộc fitted pipeline; service không làm lại. `PredictionOutputService` giữ raw prediction và áp dụng `max(0, raw)`; không làm tròn và không tạo actual hay confidence interval.

`CsvExportService` trả UTF-8 CSV bytes, giữ độ chính xác số và không ghi file. Export chỉ dành cho ứng dụng, không ghi đè research artifacts. Text có tiền tố công thức spreadsheet được bảo vệ.

## Contract và quyết định

Raw input có 11 cột; pipeline tạo 18 parent features; 114 transformed features là metadata của preprocessing đã fit, không phải số cột giao diện. Hai peak flags vẫn bị loại. Weather values giữ nguyên normalized source values, không đổi đơn vị. Season phải được cung cấp rõ ràng vì mapping mã mùa chưa xác minh. Lịch sử dùng quy ước Washington D.C.; không gọi calendar API. 24-hour request yêu cầu 24 timestamp liên tục và forecast origin lúc 00:00. Scenario phải gắn nhãn, không tự tạo weather forecast.

Nhóm đã xác nhận DEC07–DEC11 và DEC14–DEC15 trong phản hồi của người dùng ở 9B.1; supplemental record được lưu riêng, không sửa decision register lịch sử. DEC01–DEC03, DEC12–DEC13 và DEC16 vẫn chưa xác nhận. DEC12–DEC13 tiếp tục là authorization bị từ chối. Ba provenance PENDING từ Step 8 được giữ nguyên.

## Kiểm chứng synthetic và giới hạn

Tests dùng contract metadata đã lưu và synthetic inputs/predictors; chúng không truy cập raw/processed datasets. Synthetic calls không phải research predictions. Mã cung cấp interface production, nhưng thực thi nạp model/dự đoán thật bị khóa cho bước sau và cần hồ sơ xác nhận phù hợp. Academic acceptance và operational readiness vẫn `false`.


## Demo prediction v? nghi?m thu 9B.3
DEC12/DEC13 ???c x?c nh?n ri?ng cho ??ng m?t l?n n?p m?i v? hai pipeline predict. M?t h?ng ??n v? batch 24 gi? d?ng fixtures gi? ??nh, kh?ng l?y t? dataset. `row_identity` ???c gi? ? application output c?ng timestamp; preprocessing ch? ch?y n?i b? trong fitted pipeline prediction. CSV app-only ???c round-trip ki?m tra, kh?ng ghi v?o research output. Kh?ng c? ground truth n?n kh?ng c? accuracy metrics. Chi ti?t v? gi?i h?n t?i `docs/application_demo_prediction.md`; authorization ?? ti?u th?, kh?ng c?p runtime permission l?u d?i.
