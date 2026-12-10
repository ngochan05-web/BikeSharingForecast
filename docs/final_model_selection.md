# Chuẩn bị so sánh và lựa chọn mô hình cuối (Bước 7F.1)

## Phạm vi

Bước 7F.1 tổng hợp bằng chứng Temporal CV đã lưu cho ba baseline và năm cấu hình ML. Module `src/final_model_selection_preparation.py` chỉ đọc metadata, cấu hình, handoff và CV summaries đã có; không nạp dataset, không fit/predict, không chạy lại CV/tuning và không đọc target outer validation hoặc test.

Candidate registry và bảng so sánh nằm trong `outputs/model_selection/preparation/`. Kết quả tuning Random Forest sử dụng candidate `rf_cv_017` cùng OOF đã khôi phục và nghiệm thu; Gradient Boosting sử dụng candidate `gb_cv_023` từ reporting canonical sau 7E.5.1. Các metric được lấy từ artifact CV tương ứng, không trộn với kết quả Bước 6.

## Candidate và metric

Registry gồm Global Mean, Hourly Mean, Hour × Workingday Mean, Linear Regression CV, Random Forest Reference, Random Forest Tuned, Gradient Boosting Reference và Gradient Boosting Tuned. MAE clipped là thước đo CV chính. Bảng ghi thêm raw mean-fold MAE nếu có, mean-fold RMSE/R², population SD MAE (`ddof=0`), pooled OOF MAE/RMSE/R² và mức cải thiện so với Hourly Mean và Hour × Workingday Mean. Mục tiêu giảm MAE 20% là tiêu chí CV; các ngưỡng này không được dùng trực tiếp cho outer validation hoặc test.

CV chỉ có năm expanding-window folds trên outer-train và cùng folds đã được dùng trong tuning. Vì vậy ranking tuned có selection bias, không phải so sánh độc lập hoặc bằng chứng ý nghĩa thống kê. RF Tuned có mean-fold CV MAE thấp nhất trong các phương pháp được báo cáo; GB Tuned có pooled RMSE thấp hơn và pooled R² cao hơn RF Tuned. Không phương pháp nào được chọn làm mô hình cuối ở bước này.

## Đề xuất evaluation/selection protocol

Đề xuất cho một bước thực thi riêng sau khi nhóm xác nhận: fit fresh baselines/estimators trên 10.437 hàng outer-train, fit preprocessing chỉ trên outer-train, rồi đánh giá cùng 3.478 hàng outer validation. Dự kiến 3 baseline fits, 5 ML fits và 8 lần predict. Không dùng fitted fold estimators, không tuning hoặc early stopping bằng outer validation. Đây mới là kế hoạch, chưa thực thi.

Đề xuất xếp hạng bằng outer-validation clipped MAE trước, clipped RMSE sau, rồi R² nếu xác định; xem thêm CV population SD, runtime, complexity và interpretability. Tolerance `rtol=1e-10`, `atol=1e-10` chỉ để xác định tương đương số học. Không phải biên ý nghĩa thực tiễn/thống kê. Candidate eligibility và cách xử lý baseline tốt hơn ML còn chờ nhóm xác nhận; không dùng weighted composite score.

Outer validation đã được dùng cho baseline và mô hình ban đầu ở Bước 6, do đó không phải holdout chưa từng xem. Outer test vẫn bị khóa. Handoff 7F.2 ghi `selection_policy_approved=false`, `research_execution_authorized=false`, `ready_for_outer_validation_execution=false`, `final_model_selected=false`, `test_evaluated=false` và `academic_acceptance=false`.

## Giới hạn

Đánh giá CV là hồi cứu với observed historical weather, không phải weather forecast có sẵn tại forecast origin. Gap 0 dựa trên giả định label availability, chưa được xác minh với nhà cung cấp dữ liệu. Schema 18 đặc trưng thống nhất với CV nhưng chưa phải feature selection cuối cùng. Tuning trên cùng folds tạo selection bias. Kết quả Capital Bikeshare ở Washington, D.C. giai đoạn 2011–2012 không xác nhận hiệu năng tại Việt Nam hoặc 2026–2028.

Synthetic tests: `tests/test_final_model_selection_preparation.py`. Chạy preparation bằng `.\.venv\Scripts\python.exe -m src.final_model_selection_preparation --run-preparation`; lệnh này chỉ tổng hợp artifact lưu sẵn, không fit/predict nghiên cứu.

## Ki?m ch?ng k? thu?t

Full pytest: 610 passed, 0 failed, 0 skipped; 15 item m?i, to?n b? 595 node ID c? ???c gi?. `pip check` s?ch. Preparation checks: 8 PASS, 0 FAIL, 3 PENDING (quy?t ??nh/policy v? academic acceptance thu?c nh?m). Trong 1.002 ???ng d?n k? th?a t? 7E.5.1, 998 checksum kh?ng ??i; b?n thay ??i l? t?i li?u ???c ph?p, kh?ng c? file thi?u ho?c thay ??i ngo?i ph?m vi.


## B??c 7F.3 ? B?ng ch?ng outer validation ?? kh?a

B??c 7F.3 ?? ??nh gi? ?? 8 ph??ng ph?p tr?n c?ng 3.478 h?ng outer validation sau khi fit tr?n 10.437 outer-train rows. B?ng metric clipped, target assessment, prediction identity, diagnostics, checkpoints v? execution history ? `outputs/model_selection/outer_validation/`. MAE l? primary metric; Hourly Mean outer-validation MAE l? 134.1033365415 v? ng??ng gi?m 20% l? 107.2826692332. Linear Regression, RF Reference, RF Tuned, GB Reference v? GB Tuned th?p h?n ng??ng; ba baseline kh?ng. ??y l? k?t qu? outer-validation theo c?u h?nh ?? kh?a, ch?a ph?i quy?t ??nh m? h?nh cu?i.

Outer validation ?? ???c d?ng ? B??c 6 v? kh?ng ???c g?i l? untouched holdout. Kh?ng c? test target ???c ph?n t?ch. T?m logical evaluations ho?n t?t v?i 9 fit/9 predict calls v? m?t l?n Linear Regression ??u ti?n l?i diagnostics sau predict v? ???c retry ??ng m?t l?n theo authorization supplement 7F.3.1. Ba baseline checkpoint ???c t?i s? d?ng. Final selection, refit, test evaluation, operational readiness v? academic acceptance ??u false. Xem [outer validation evaluation](outer_validation_evaluation.md) v? `outputs/model_selection/outer_validation/step7f4_handoff.json`.


## B??c 7F.4 ? So s?nh outer validation v? kh?a c?u h?nh (2026-12-07)

?p d?ng selection policy ?? x?c nh?n l?n t?m checkpoint outer validation ?? l?u. ??y l? b??c ??c artifact; kh?ng c? fit/predict m?i, kh?ng tuning, kh?ng refit v? kh?ng ??c target test. Outer validation ?? ???c d?ng ? B??c 6 n?n kh?ng ph?i t?p untouched.

Theo MAE clipped ??y ?? v? th? t? tie-break ?? x?c nh?n, ph??ng ph?p ??ng ??u l? Random Forest Reference: MAE 90.4028366878, RMSE 123.379045, R? 0.672714. Runner-up l? Random Forest Tuned v?i MAE 90.4527034215. Ch?nh l?ch MAE l? 0.0498667338 l??t/gi? (0.05513% MAE runner-up), kh?ng ph?i ki?m ??nh ? ngh?a th?ng k? ho?c bi?n t??ng ???ng th?c ti?n. Random Forest Tuned c? RMSE th?p h?n v? R? cao h?n; MAE v?n l? ti?u ch? ch?nh ?? ch?t.

Ng??ng gi?m 20% ???c t?nh t? Hourly Mean outer validation th?c t?: MAE 134.1033365415, ng??ng 107.2826692332. Linear Regression CV, RF Reference, RF Tuned, GB Reference v? GB Tuned th?p h?n ng??ng; ba baseline kh?ng th?p h?n ng??ng. ??y ch? l? ??nh gi? outer validation.

C?u h?nh ???c kh?a l? RandomForestRegressor v?i n_estimators=100, criterion=squared_error, max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=1.0, bootstrap=true, random_state=42, n_jobs=2; fingerprint `f3a6f7586176fdd5dc6d85d24484268e0f31c3598619c16d32760eefa90d5210`. Kh?a ch? l?u c?u h?nh v? provenance; kh?ng ch?a estimator ?? fit. Chi ti?t artifact v? selection trace n?m trong `outputs/model_selection/final_selection/`.

Academic acceptance=false; final refit=false; test_evaluated=false; ready_for_test_execution=false; operational_readiness=false. CV tuning ranking c? selection bias; observed weather l? th?i ti?t l?ch s?, kh?ng ph?i forecast th?i ti?t; gap=0 ph? thu?c gi? ??nh label availability; schema 18 ??c tr?ng ch?a ph?i feature selection cu?i c?ng. K?t qu? Washington, D.C. 2011?2012 kh?ng x?c nh?n hi?u n?ng cho Vi?t Nam ho?c 2026?2028. Nh?m c?n t? r? so?t artifact, ho?n thi?n nh?n ??nh v? b?o v? quy?t ??nh h?c thu?t.


## B??c 7F.5 ? Nghi?m thu k? thu?t (2026-12-08)

Nghi?m thu artifact ch? ??c ??t 14 PASS, 0 FAIL, 2 PENDING kh?ng ch?n k? thu?t. T?m checkpoint/27.824 prediction identities ???c x?c minh; 16 raw/clipped metrics ???c t?nh l?i, sai kh?c l?n nh?t b?ng 0. Policy ?? l?u ???c ?p d?ng l?i ??c l?p v? kh?p c?u h?nh kh?a Random Forest Reference; runner-up l? Random Forest Tuned, MAE ch?nh 0,0498667337550. Kh?ng c? fit/predict nghi?n c?u m?i. Test ch?a ???c ??c/??nh gi?, c?u h?nh ch?a refit v? `academic_acceptance=false`. Chi ti?t t?i [docs/final_model_selection_acceptance.md](final_model_selection_acceptance.md) v? `outputs/model_selection/acceptance/`.


Ki?m tra cu?i: full suite 688 passed, 0 failed, 0 skipped; 25 pytest item m?i, gi? nguy?n ?? 663 node ID tr??c 7F.5. `pip check`: No broken requirements found. Snapshot SHA-256: 1.126 ???ng d?n c?; 1.122 kh?ng ??i, 4 thay ??i t?i li?u trong ph?m vi cho ph?p, 0 thi?u, 0 thay ??i ngo?i ph?m vi. Kh?ng ph?t sinh research fit/predict.
