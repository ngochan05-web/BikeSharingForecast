# Báo cáo Random Forest Temporal CV — Bước 7D.4

## Phạm vi

Báo cáo này tổng hợp Random Forest Reference và 20 cấu hình tuning trên năm temporal folds, chỉ từ artifact 7D.2/7D.3 đã lưu. Không fit, predict, chạy lại CV, dùng outer validation/test hoặc chọn mô hình cuối.

## Kết quả chính

Best searched candidate là `rf_cv_017`, cấu hình `n_estimators=100`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=0.5`. Mean fold clipped MAE là 47.4406372455, population SD 16.2311310921, pooled OOF MAE 47.4610339618, RMSE 74.3371879245 và R² 0.7118172788.

Reference có mean fold MAE 48.1921813379, SD 15.9321458697, pooled OOF MAE 48.2165714150, RMSE 75.3289626315 và R² 0.7040763638. Mean-fold MAE giảm 0.751544 (1.5595%) nhưng population SD tăng 0.298985; không kết luận stability tốt hơn.

So với Hour × Workingday Mean, best searched candidate cải thiện mean fold MAE 3.0181%; so với Hourly Mean là 24.7781%; so với clipped Linear Regression là 11.3606%. Cả 20 candidate nằm dưới ngưỡng giảm 20% Hourly Mean trên mean-fold và pooled scope theo artifact hiện tại; đây là kết quả CV đã được dùng trong search, không phải đánh giá độc lập. 11 candidate tốt hơn Reference, 18 tốt hơn baseline mạnh nhất, 20 tốt hơn Linear Regression theo mean fold MAE. 8 candidate đồng thời cải thiện mean MAE và giảm population SD so với Reference.

Theo fold, `rf_cv_017` kém Reference 0.274003 MAE ở Fold 1; tốt hơn ở Folds 2–5 lần lượt 1.917363, 1.860834, 0.163861 và 0.089666. Không suy ra nguyên nhân biến động nhu cầu chỉ từ các con số này.

## Kiểm tra artifact và xử lý serialization

Đã xác minh 9 artifact preparation, 18 reference artifacts, 21 tuning summary artifacts và 100 checkpoint. Tuning OOF có 105.020 dòng. Timestamp trong OOF/checkpoint được serialize từ row identifier thành thời gian gần epoch 1970; boundary fields trong tuning fold metrics cũng lưu row positions. Report khôi phục OOF timestamp qua `(fold_id, row_identifier)` với validation membership đã xác nhận và dùng Reference fold metadata cho boundary dates trong bảng đối chiếu. Khôi phục chỉ trong bộ nhớ; artifact nghiên cứu nguồn được giữ nguyên.

Linear Regression comparison dùng summary row `clipped`, không dùng `raw`. Metrics được đối chiếu từ predictions đã lưu, không làm tròn đầu vào. Tuned feature importance không có artifact và được ghi unavailable; chỉ Reference grouped impurity importance được tổng hợp.

Execution audit: 100 candidate-fold evaluations/checkpoints hợp lệ; 100 fit và predict thành công trong lần chạy nghiên cứu thành công; 101 fit/predict calls tích lũy gồm một attempt lỗi sau fit/predict; hai lỗi postprocessing được khôi phục từ checkpoint. Reporting 7D.4 không tạo thêm fit/predict. Thời gian attempt lỗi không có trong artifact và không được ước lượng.

## Artifact và kiểm tra

`outputs/cross_validation/random_forest/reporting/` chứa 16 CSV, `random_forest_cv_report.json`, `step7d5_handoff.json` và 20 PNG trong `figures/`. Notebook 06 giữ nguyên 36 cell cũ (17 code cell), thêm 12 cell (6 code cell); Run All thành công 23/23 code cell. Hình là PNG khoảng 300 DPI; visual QA đã xem contact sheet của đủ 20 hình.

## Giới hạn

- Tuning score có selection bias vì các candidate được xếp hạng trên cùng folds.
- Chưa đánh giá độc lập trên outer validation/test; chưa chọn hoặc refit mô hình cuối.
- Observed weather không phải weather forecast có sẵn tại forecast origin.
- Gap=0 dựa trên giả định label availability do nhóm xác nhận.
- Schema 18 đặc trưng chưa phải feature selection cuối; impurity importance không chứng minh nhân quả.
- Năm folds không phải mẫu độc lập để suy luận ý nghĩa thống kê.
- Dữ liệu Washington D.C. 2011–2012 không chứng minh khả năng vận hành cho Việt Nam hoặc 2026–2028.
- Nhóm cần tự hoàn thiện observation/interpretation và nghiệm thu học thuật.

`academic_acceptance=false`. `rf_cv_017` chỉ là best searched candidate, chưa phải final model.

## X?c minh k?t th?c B??c 7D.4

Run All Notebook 06 ?? th?c thi 23/23 code cell b?ng interpreter `.venv\Scripts\python.exe`, kh?ng c? error output; 36 cell ngu?n c? ???c gi? nguy?n. To?n suite pytest thu th?p v? passed 524/524, 0 failed, 0 skipped; 7 node ID m?i, gi? nguy?n to?n b? 517 node ID t? snapshot 7D.3. `pip check` kh?ng ph?t hi?n dependency l?i. SHA-256 tr?n 627 ???ng d?n b?o v?: 621 kh?ng ??i, 6 thay ??i n?m trong danh s?ch t?i li?u/Notebook ???c ph?p, 0 file thi?u v? 0 thay ??i ngo?i ph?m vi.

Bi?u ?? x?p h?ng ?ng vi?n ?? ???c m? xem l?i sau khi chuy?n legend ra ngo?i v?ng d? li?u; c?c h?nh c?n l?i ???c ki?m tra qua contact sheet. ??y l? x?c minh k? thu?t, kh?ng ph?i nghi?m thu h?c thu?t. `academic_acceptance=false`; ch?a d?ng outer validation/test, ch?a refit m? h?nh cu?i v? ch?a ch?y Gradient Boosting CV.

### Nghi?m thu 7D.5
Acceptance ghi nh?n 9 preparation + 18 reference + 21 tuning summary + 38 reporting artifacts = 86 artifact t?ng h?p; 100 checkpoint b? sung t?o th?nh 186 file v?t l?. Timestamp epoch-nanosecond ???c ki?m tra tr?n 105.020 OOF rows v? to?n b? checkpoint; recovery report l?u ri?ng ph??ng ph?p v? provenance. 20 PNG ???c ki?m tra tr?c quan trong contact sheet, 8 h?nh ???c m? ri?ng; SHA kh?c snapshot 7D.4 ???c ghi trong manifest v? ki?m tra l?i tr?c quan. Notebook evidence ???c t?i s? d?ng v? n?i dung/checksum kh?ng ??i. Chi ti?t PASS/FAIL/PENDING trong final report; nh?m v?n ph?i t? ho?n thi?n ph?n h?c thu?t.

## K?t qu? nghi?m thu k? thu?t 7D.5

?? x?c minh 86 artifact t?ng h?p (9 preparation, 18 reference, 21 tuning summary, 38 reporting) v? 186 file v?t l? t?nh c? 100 checkpoint. L?i timestamp b?t ngu?n t? `pd.Timestamp(int)` di?n gi?i positional `RangeIndex` th?nh nanosecond k? t? epoch; fold boundary c?ng t?ng l?u row position. Acceptance kh?i ph?c metadata ri?ng trong b? nh?/artifact acceptance qua `(fold_id, row_identifier)` ??i chi?u ch?nh x?c membership c? th? t?, sau ?? ??i chi?u actual v?i Reference. To?n b? 100 checkpoint v? 105.020 OOF rows (bao g?m 5.251 d?ng c?a `rf_cv_017`) kh?p row identity, actual, prediction v? sai s?; artifact ngu?n kh?ng b? s?a.

T?o acceptance manifest, checks, timestamp alignment audit, recovery report, final report v? handoff. 20 PNG ?? ???c xem qua contact sheet; 10 h?nh quan tr?ng c?ng ???c m? ri?ng. Notebook 06 kh?ng ??i n?n t?i s? d?ng b?ng ch?ng 23/23 code cells th?nh c?ng. Regression tests timestamp d?ng fixture synthetic. Full suite: 532 passed, 0 failed, 0 skipped; 8 item m?i, b?o to?n 524 node ID c?. `pip check` s?ch. Handoff ch? cho ph?p chu?n b? Gradient Boosting CV khi ki?m tra k? thu?t v? SHA ??t; kh?ng cho ph?p ch?y CV/tuning. `academic_acceptance=false`; kh?ng d?ng outer validation/test, kh?ng refit v? kh?ng fit/predict nghi?n c?u trong 7D.5.

C?c gi?i h?n c?n l?i: candidate selection tr?n c?ng CV folds c? selection bias; weather l? quan s?t l?ch s?; gap=0 ph? thu?c gi? ??nh label availability c?a nh?m; schema 18 ??c tr?ng ch?a ph?i feature selection cu?i; tuned feature importance kh?ng c? do kh?ng refit; ch?a c? nghi?m thu h?c thu?t ho?c operational readiness.
