# Bước 7G.3 — Refit cuối trên Development Set

## Phạm vi

Đã refit ba baseline và cấu hình Random Forest Reference đã khóa trên toàn bộ Development Set (outer-train + outer-validation). Đây là refit kỹ thuật trên dữ liệu phát triển; không tạo dự đoán hoặc metric, không đọc các hàng Test và không đánh giá Test.

## Dữ liệu và cấu hình

- Tập phát triển: 13.915 dòng, từ 2011-01-01 00:00 đến 2012-08-07 23:00; giữ nguyên giờ quan sát và không nội suy giờ thiếu.
- Dataset SHA-256: `e9214426e557b2696f76a13d94da75d1e30284c0a52a364b68e1dc96b1b835c1`.
- Mô hình đã khóa: `random_forest_reference`; schema CV 18 đặc trưng; preprocessing và cấu hình lấy từ configuration lock.
- CSV được nhận diện bằng SHA-256 đầy đủ, sau đó parser chỉ đọc 13.915 hàng đầu và các cột được cho phép; `casual`, `registered`, `dteday`, `yr` không được nạp.

## Thực thi và lưu trữ

Đã thực hiện 4 research fit: Global Mean, Hourly Mean, Hour × Workingday Mean và Random Forest Reference. Có 0 research predict, 0 lần thử lỗi và 0 retry. Bốn checkpoint cùng model artifacts đã qua kiểm tra checksum, provenance và fitted-state; lượt resume tiếp theo chỉ xác minh, không fit/predict. RF dùng CSR float64 và 114 đặc trưng biến đổi trên Development Set; số này là quan sát của lần fit này, không phải hằng số schema.

Mô-đun `src/final_refit_research.py` thực hiện preflight, kiểm soát phạm vi dữ liệu, ghi authorization, refit, lưu checkpoint/model và xác minh resume. Chức năng metadata-only làm mới manifest không gọi fit/predict. Model files được lưu trong `outputs/final_evaluation/refit/models/`; báo cáo, profiles, diagnostics, checkpoints và manifest nằm trong `outputs/final_evaluation/refit/`.

## Bảo vệ Test và giới hạn

Không truy cập target Test, không tạo prediction/metric Test, không chạy tuning và không refit cấu hình khác. Handoff 7G.4 chỉ cho phép xem xét cấp quyền Test riêng; `ready_for_test_execution=false`, `test_evaluation_authorized=false`, `test_evaluated=false`, `operational_readiness=false` và `academic_acceptance=false`. Kết quả lịch sử vẫn chịu giới hạn observed weather, giả định gap=0, selection bias của CV và phạm vi dữ liệu Washington, D.C. 2011–2012. Nhóm cần kiểm tra và giải thích mã/artifact, hoàn thiện nhận định và tự thực hiện nghiệm thu học thuật.

## Hỗ trợ AI

Codex hỗ trợ triển khai runner, synthetic regression tests, thực hiện đúng bốn fit được ủy quyền, xác minh persistence/checkpoints và tạo hồ sơ kỹ thuật. Không có research prediction hay đánh giá Test. Nhóm sinh viên cần tự kiểm chứng và có khả năng giải thích phần mã, cấu hình và giới hạn trước bước tiếp theo.

## Kiểm chứng cuối 7G.3

Synthetic regression tests mới: 13 passed. Toàn bộ suite: 762 passed, 0 failed, 0 skipped; cả 749 node ID trước bước này được giữ nguyên, có 13 node ID mới. `pip check` không phát hiện dependency lỗi. SHA-256 đối chiếu 1.177 đường dẫn kế thừa: 1.174 không đổi, 3 thay đổi được phép, 0 thay đổi ngoài phạm vi và 0 file thiếu. Manifest 32 dòng đã đối chiếu lại kích thước và SHA-256 từng file; checksum final report khớp. Lịch sử artifact và snapshots trước đó không bị ghi đè.
