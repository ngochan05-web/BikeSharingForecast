# Nghiệm thu Gradient Boosting Temporal CV (Bước 7E.5)

## Phạm vi và kết quả

Bước này chỉ đọc checkpoint, OOF predictions, báo cáo và bằng chứng đã lưu. Không fit/predict mô hình, không chạy lại CV/tuning, không đọc outer validation/test target, không sửa Notebook 06 hoặc artifact nghiên cứu nguồn.

Thư mục nguồn có 249 file vật lý duy nhất: preparation 11, reference 26, tuning 172 và reporting 40. Trong tuning có 145 candidate checkpoint và 5 Reference reuse records; Reference có 5 checkpoint. Có một file log `.tmp` được giữ nguyên và đánh dấu PENDING, không xem là artifact hoàn chỉnh.

Acceptance kiểm tra được 53 PASS và 1 FAIL. Vì lỗi report dưới đây còn tồn tại trong artifact nguồn, technical acceptance=false và `ready_for_final_model_comparison_preparation=false`. Academic acceptance, operational readiness, outer validation, test evaluation và final selection đều false.

## Kiểm tra OOF và metrics

Có 30 candidate × 5.251 dòng = 157.530 tuning OOF rows. 145 checkpoint cùng 5 reuse records phủ đủ 150 candidate-fold pairs. Từng OOF candidate được ghép theo `(fold_id, row_identifier)` với GB Reference; timestamp, actual, forecast origin 00:00 và hour index khớp. Tổng cộng 37 bảng method/candidate alignment được xác nhận. Các metrics raw/clipped trên Reference và 30 candidates được tính lại qua `src.metrics`; sai số tuyệt đối lớn nhất là 0. Clipping và residual được kiểm tra trực tiếp từ OOF đã lưu.

Reference: clipped mean-fold MAE 50,175686; population SD MAE 11,600467; pooled MAE 50,189490; pooled RMSE 74,119654; pooled R² 0,713501. Có 276 raw predictions âm và clipping thay đổi 276 prediction.

Best searched candidate là `gb_cv_023` (không phải mô hình cuối): clipped mean-fold MAE 47,476564; population SD 18,429065; pooled MAE 47,494672; pooled RMSE 72,670214; pooled R² 0,724597; 320 raw predictions âm. Ranking 30 ứng viên khớp policy đã khóa; top 5: `gb_cv_023`, `gb_cv_017`, `gb_cv_021`, `gb_cv_004`, `gb_cv_026`. Cách biệt MAE của hạng 1 và 2 là 0,059758. Cả 18/30 ứng viên đạt cả hai ngưỡng giảm MAE 20% so với Hourly Mean.

RF Tuned có mean-fold MAE 47,440637, thấp hơn GB Tuned một khoảng nhỏ; GB Tuned có pooled RMSE và R² tốt hơn trong so sánh đã lưu, đồng thời population SD MAE lớn hơn. So với GB Reference, GB Tuned cải thiện 3 fold và kém hơn 2 fold. Các fold không phải mẫu độc lập để suy luận; không diễn giải khác biệt như có ý nghĩa thống kê.

## Blocker báo cáo logical evaluations

`gradient_boosting_cv_report.json` của 7E.4 ghi `source_artifact_verification.logical_evaluations=300`. Đây là số dòng fold metrics (30 candidate × 5 fold × 2 loại raw/clipped), không phải số lượt candidate-fold. Tuning execution log, proposal và 145 checkpoint + 5 reuse record cùng xác nhận 150 logical evaluations. Acceptance đánh dấu mục này FAIL và không sửa báo cáo nguồn. Cần một bước sửa chữa/phê duyệt riêng để hiệu chỉnh báo cáo 7E.4; không chạy lại nghiên cứu để xử lý sai khác này.

## Artifact và giới hạn

Acceptance tạo manifest, bảng checks, bảng metrics tính lại, ranking verification, timestamp alignment, checkpoint/reuse audit, figure verification, final report và handoff 7F trong `outputs/cross_validation/gradient_boosting/acceptance/`. Mười tám hình được đối chiếu SHA-256 với figure manifest 7E.4 và bằng chứng visual review có hash. Notebook 06 được xác minh bằng SHA và execution evidence 28/28 code cells từ 7E.4; không chạy lại trong bước này.

Reference preprocessing có 109, 110, 113, 114, 114 transformed features; có 560 transformed importance rows, 90 grouped rows, 500 tree diagnostics và 500 train-loss rows. Tuned feature importance không có artifact riêng; không tái dựng estimator.

Các giới hạn vẫn gồm selection bias do xếp hạng trên cùng folds, observed weather không phải forecast weather tại origin, gap=0 phụ thuộc giả định label availability, schema 18 chưa phải feature selection cuối, và chưa đánh giá độc lập trên outer validation/test. Kết quả Washington, D.C. 2011–2012 không xác nhận hiệu năng tại Việt Nam hoặc 2026–2028. Nhóm cần tự hoàn thiện diễn giải và nghiệm thu học thuật.

## Kiểm thử và lệnh

Synthetic regression tests mới: 14 pytest items; trước bước 571, sau bước 585; 571 node ID cũ được giữ nguyên. Chạy acceptance chỉ bằng lệnh tường minh:

```powershell
.\.venv\Scripts\python.exe -m src.gradient_boosting_cv_acceptance --run-acceptance
.\.venv\Scripts\python.exe -m pytest -v --basetemp=.pytest_tmp_codex -p no:cacheprovider
.\.venv\Scripts\python.exe -m pip check
```

Full suite: 585 passed, 0 failed, 0 skipped; 14 pytest items mới và toàn bộ 571 node ID cũ được bảo toàn. `pip check` sạch. SHA-256: 990/990 đường dẫn cũ hiện diện, 985 không đổi, 5 thay đổi tài liệu trong phạm vi cho phép, 0 thiếu và 0 thay đổi ngoài phạm vi. Snapshot trước/sau ở `outputs/verification/gradient_boosting_cv_7e5_protected_sha256_before.json` và `_after.json`.

Handoff 7F được tạo nhưng readiness=false do lỗi report logical-evaluations. Không có bước 7F nào được thực hiện.


## Re-acceptance 7E.5.1 (2026-12-07)

B?n nghi?m thu ??u 7E.5 ???c gi? nguy?n t?i correction backups v?i k?t qu? l?ch s? 53 PASS/1 FAIL. Nguy?n nh?n FAIL l? b?o c?o d?ng s? metric rows l?m `logical_evaluations`; 7E.5.1 s?a b? ??m v? ki?m tra unique candidate-fold identity/variant/proposal/fold/execution coverage. Sau hi?u ch?nh, acceptance ??t 56 PASS, 0 FAIL, 1 PENDING. PENDING d?nh cho vi?c kh?ng th? ch?ng minh ch?nh x?c attempt ID c?a `.tmp` c? ph?i attempt g?p PermissionError hay kh?ng. File v?n ???c gi? nguy?n; l? JSON h?p l? tr?ng th?i RUNNING v?i 91 evaluation identities, v? to?n b? 91 c?p hi?n c? m?t COMPLETE trong final execution log. Do ?? file kh?ng ???c xem l? k?t qu? ho?n t?t v? kh?ng c?n t?nh to?n v?n c?a 150 c?p ?? x?c minh.

Technical acceptance=true; `step7f_handoff.json` cho ph?p chu?n b? b??c so s?nh cu?i nh?ng kh?ng cho ph?p outer validation, l?a ch?n/refit m? h?nh ho?c tri?n khai. Academic acceptance, operational readiness, outer validation/test, final model selection/refit v?n false. Kh?ng th?c hi?n B??c 7F. Correction provenance v? b?n g?c: `outputs/cross_validation/gradient_boosting/corrections/7e5_1/`.
