# Nghiệm thu kỹ thuật phân tích sai số — Bước 8F

## Phạm vi

Bước 8F đối chiếu hồ sơ đã lưu của 8A–8E. Không chạy lại residual/grouped analysis, không fit/predict, không nạp mô hình và không mở dataset. Metadata-only access được cấp ở 8C cho đúng 3.464 row identities; log xác nhận không materialize target và quyền đã đóng. 8F chỉ đọc saved artifacts.

## Kết quả theo giai đoạn

- **8A:** 28/28 preparation checks PASS; protocol, metric contract, configuration và R² display reconciliation được lưu.
- **8B:** 4 phương pháp cùng 3.464 Test identities (13.856 method-row identities); 40 giờ tự nhiên thiếu không được nội suy. Verification ghi 25 PASS, 0 FAIL và 2 PENDING không chặn liên quan provenance kế thừa.
- **8C:** 12/12 acceptance checks và 52/52 integrity checks PASS. Metadata-only access materialize 3.464 metadata rows, 0 target rows và đã đóng. Có 15 hình với visual review evidence đã lưu.
- **8D:** 35/35 acceptance checks và 26/26 integrity checks PASS. Importance xuất phát từ Random Forest Reference final refit; không deserialize model. Có 9 hình mới và 2 hình tái sử dụng.
- **8E:** 44 PASS, 0 FAIL, 3 PENDING kế thừa không chặn; 8 objective rows, 20 limitations, 8 future experiments, 5 application proposals.

## Mô hình và metric canonical

Mô hình được khóa là Random Forest Reference, fingerprint `f3a6f7586176fdd5dc6d85d24484268e0f31c3598619c16d32760eefa90d5210`. Artifact cấu hình khóa là metadata về cấu hình, không chứa fitted estimator. Checksum/provenance của model artifact được đọc từ acceptance report 7G.6; không mở hoặc deserialize file model.

| Phương pháp | MAE | RMSE | R² |
|---|---:|---:|---:|
| Global Mean | 174.722256914507 | 232.142977676356 | -0.110865424986 |
| Hourly Mean | 113.450937016713 | 166.990417639421 | 0.425177909238 |
| Hour × Workingday Mean | 101.181909721663 | 144.516370843693 | 0.569488812325 |
| Random Forest Reference | 86.259092763664 | 123.083460279014 | 0.687715993481 |

Các nguồn canonical khớp trong tolerance `1e-10`. Giá trị R² `0.687715` trong tài liệu lịch sử 7G.4 là cách cắt chữ số; canonical full precision làm tròn chuẩn sáu chữ số là `0.687716`. Tài liệu lịch sử được giữ nguyên.

Trong residual summary đã lưu, bias của Random Forest Reference là `78.850512605851`, với 2.924 underpredictions và 540 overpredictions. Đây là mô tả của Test, không xác định nguyên nhân hoặc hiệu chỉnh dự báo.

## Objective, interpretation và giới hạn

8E ghi 3 mục tiêu ACHIEVED, 3 PARTIALLY_ACHIEVED và 2 NOT_EVALUATED. Trạng thái cùng bằng chứng từng mục được giữ trong bảng objective reconciliation; nhóm cần hoàn thiện phần đánh giá học thuật. Importance MDI và tree diagnostics được trình bày như mô tả cách mô hình sử dụng đầu vào, không phải tác động nhân quả. Kết quả thuộc Capital Bikeshare tại Washington, D.C., 2011–2012; không xác nhận hiệu năng tại TP. Hồ Chí Minh, giai đoạn 2026–2028 hoặc điều phối xe theo trạm. Observed weather không đại diện forecast weather tại forecast origin.

Ba provenance PENDING được bảo lưu: thiếu before-digest lịch sử Bước 7; provenance log tạm Gradient Boosting chưa xác minh; dataset không được mở/băm lại sau khi quyền metadata-only đóng. Hai mục provenance đầu cũng xuất hiện dưới mã kiểm tra khác ở 8B nhưng là cùng các vấn đề kế thừa, không phải lỗi kỹ thuật mới.

## Biểu đồ, notebook và review học thuật

Figure acceptance đối chiếu path, checksum và visual review evidence từ manifest. Expected inventory gồm 15 hình 8B, 15 hình 8C, 9 hình mới và 2 hình tái sử dụng ở 8D; 8E không tạo PNG. Không mở lại hoặc tạo lại hình khi hash và visual QA evidence còn phù hợp.

Notebook 08 có 58 cell, 26 code cells; execution evidence 8E ghi 26/26 thành công, không error output, giữ source prefix 41 cell. Notebook không chạy lại trong 8F. Academic review checklist tổng hợp số observation rows và trường student/reviewer hiện có mà không ghi đè nội dung nhóm.

## Handoff và giới hạn quyền

Handoff Bước 9 chỉ chuyển metadata về mô hình khóa, fingerprint, checksum đã lưu, schema, contract đầu vào, metric, artifact và giới hạn nghiên cứu. Nó không cấp quyền nạp model hoặc chạy prediction. Academic acceptance và operational readiness tiếp tục `false`; nhóm cần tự kiểm chứng, viết nhận định và hoàn thiện checklist học thuật.

Kết quả kiểm tra cuối, test inventory, SHA-256 và trạng thái handoff được lưu trong `outputs/error_analysis/acceptance/` và `outputs/verification/`. Technical acceptance chỉ PASS khi tất cả mandatory checks đạt, full suite và pip check sạch, không còn blocking PENDING và protected paths không có thay đổi ngoài phạm vi.

## K?t qu? nghi?m thu B??c 8F

K?t qu? ki?m tra h? s? l?u: 8F t?o 30 acceptance checks PASS, 0 FAIL v? 3 PENDING kh?ng ch?n (provenance k? th?a). Full pytest ??t 927 passed, 0 failed, 0 skipped; b?o to?n 897 node ID c? v? th?m 30 test. pip check s?ch. SHA-256 ??i chi?u 1.723 ???ng d?n n?n: 1.720 kh?ng ??i, 3 thay ??i t?i li?u ???c ph?p, 0 ngo?i ph?m vi, 0 thi?u; dataset kh?ng ???c m? ho?c b?m. Notebook 08 v? c?c artifact nghi?n c?u l?ch s? ???c b?o to?n. Handoff 9 c? th? m? b??c chu?n b? demo khi technical acceptance PASS, nh?ng kh?ng c?p quy?n n?p m? h?nh ho?c d? b?o. Academic acceptance v? operational readiness v?n false.

## Đối chiếu mục tiêu với Bước 1

Bảng `error_analysis_objective_reconciliation.csv` ánh xạ OBJ01–OBJ07 lần lượt tới bảy mục tiêu trong §3 của `docs/problem_definition.md`; OBJ08 được gắn nhãn `GEOGRAPHIC_EXTENSION` vì điều kiện mở rộng TP. Hồ Chí Minh nằm trong phạm vi/hướng phát triển, không phải một mục tiêu độc lập trong danh sách §3. OBJ01–OBJ05 là mục tiêu nghiên cứu cốt lõi; OBJ06 ghi nhận diễn giải ứng dụng ở cấp hệ thống; OBJ07 là mục tiêu định hướng tương lai. Trạng thái thành tựu tiếp tục giữ nguyên từ register 8E. Đặc biệt, OBJ07 vẫn `NOT_EVALUATED`; nhóm cần tự rà soát xem phần phân loại khả năng và yêu cầu dữ liệu trong tài liệu có đáp ứng ý định mục tiêu hay không. Đây là nội dung rà soát học thuật, không làm thay đổi nghiệm thu kỹ thuật.
