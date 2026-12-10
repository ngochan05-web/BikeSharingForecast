# Temporal Cross Validation — thiết kế Bước 7A

## Phạm vi

Bước này thiết kế folds và kiểm soát leakage. Không fit/predict mô hình, không chạy Baseline CV, không tính metric mô hình và không sử dụng target validation/test. `src/temporal_cv.py` chỉ đọc cột `timestamp` của 10.437 dòng outer-train để lập folds; SHA-256 dataset chỉ dùng nhận dạng artifact.

## Kiểm tra nguồn gốc đặc trưng

Audit 20 feature candidates nằm tại `outputs/cross_validation/feature_leakage_audit.csv`. Raw inputs không chứa `cnt`, `casual`, `registered`, `instant`, `yr` hoặc datetime thô. Feature Engineering hiện tại không nhận target và các công thức dòng hiện tại chỉ dùng lịch/giờ hoặc giá trị thời tiết cùng dòng.

Hai cờ giờ cao điểm `is_rush_hour` và `is_nonworking_peak` được tính từ `workingday`/`hr`, nhưng các cửa sổ 07–09, 16–19 và 12–16 có bằng chứng thống kê `cnt` trên toàn bộ outer-train (`peak_window_evidence.csv`, EDA biểu đồ 03/10). Vì vậy, lựa chọn các ngưỡng có nguy cơ mang thông tin thiết kế từ giai đoạn thời gian muộn hơn vào folds sớm. Chúng tạm thời bị loại khỏi **đề xuất CV**; đây chưa phải feature selection cuối cùng.

`day_period` dùng các khối giờ 00–05, 06–11, 12–17, 18–23. Tài liệu Feature Engineering mô tả đây là quy ước cố định, không được tối ưu bằng mô hình. Các dòng evidence EDA dùng chung có thống kê target nhưng không chứng minh rằng chính các ranh giới này được chọn từ target. Rủi ro leakage trực tiếp thấp hơn hai peak flags; vẫn để nhóm rà soát. Không có snapshot cũ cho các chữ ký evidence changed, nên không thể định lượng thay đổi bằng chứng cũ–mới hoặc suy đoán nguyên nhân.

Các thời tiết (`weathersit`, `temp`, `atemp`, `hum`, `windspeed`) là quan sát lịch sử. Với dự báo vận hành, chúng phải đến từ forecast hoặc scenario có sẵn tại thời điểm dự đoán; dùng quan sát thời tiết tương lai trong backtest là giới hạn availability, dù không phải target leakage. Các cột lịch cần quy ước calendar Washington D.C.; season mapping và holiday calendar còn cần nhóm kiểm tra.

## Feature schema đề xuất

18 candidate features (provisional): 11 raw features và 7 derived features, giữ `hour_sin`, `hour_cos`, `month_sin`, `month_cos`, `is_weekend`, `day_period`, `hour_workingday`; tạm loại hai cờ peak nêu trên. Nhóm categorical: `season`, `mnth`, `hr`, `weekday`, `weathersit`, `day_period`, `hour_workingday`; binary: `holiday`, `workingday`, `is_weekend`; numerical: `temp`, `atemp`, `hum`, `windspeed`, `hour_sin`, `hour_cos`, `month_sin`, `month_cos`. Đây là proposal, `student_approval=false`, chưa phải schema cuối cùng. Chi tiết từng nguồn/rule/limitation ở JSON proposal và CSV audit.

## Temporal folds

Thiết kế expanding-window 5-fold theo ngày lịch trên outer-train 2011-01-01 00:00–2012-03-15 23:00, không shuffle. Nửa đầu theo ngày lịch làm initial train; phần còn lại chia thành 5 khối validation liền nhau, mỗi khối 44 ngày. Ngày lịch không bị cắt đôi; folds validation không chồng lấn; các giờ vắng giữ nguyên và được đếm là missing. Fold membership chỉ chứa `fold_id`, `timestamp`, `row_identifier`, `split_role`; không có target/features. Không sinh membership outer validation hoặc test.

| Fold | Train rows | Train đến | Validation | Validation rows | Missing validation hours |
|---|---:|---|---|---:|---:|
| 1 | 5.186 | 2011-08-08 23:00 | 2011-08-09–2011-09-21 | 1.040 | 16 |
| 2 | 6.226 | 2011-09-21 23:00 | 2011-09-22–2011-11-04 | 1.055 | 1 |
| 3 | 7.281 | 2011-11-04 23:00 | 2011-11-05–2011-12-18 | 1.055 | 1 |
| 4 | 8.336 | 2011-12-18 23:00 | 2011-12-19–2012-01-31 | 1.050 | 6 |
| 5 | 9.386 | 2012-01-31 23:00 | 2012-02-01–2012-03-15 | 1.051 | 5 |

## Gap và dự báo 24 giờ

`problem_definition.md` mô tả 24 dự đoán theo giờ tiếp theo; `prediction_input_contract.json` yêu cầu forecast/scenario cho thời tiết tương lai. Tài liệu chưa chốt nhãn giờ gần nhất sẵn sàng khi nào, dự báo được cập nhật cuốn chiếu hay tạo trọn lô 24 giờ tại một origin, và weather forecast được giả lập thế nào trong backtest. Vì vậy artifact dùng **gap 0 như phương án thiết kế tạm** để lập fold theo ngày, `gap_status=PENDING_STUDENT_CONFIRMATION`; 24-hour horizon tự nó không chứng minh cần gap 24. Không chạy CV mô hình cho tới khi nhóm xác nhận gap và cách dựng input tại forecast origin.

## Contract khi thực hiện CV ở bước sau

- Tạo/cloning Pipeline chưa fit bên trong mỗi fold; chỉ fit preprocessing/model trên fold-train; validation chỉ transform/predict.
- Fit từng baseline trên fold-train, gồm fallback nhóm chưa quan sát; không dùng outer-train global means.
- MAE chính; RMSE và R² bổ sung; giữ raw, clipping `max(0, raw)` cho scoring theo chính sách hiện có, không làm tròn.
- Báo cáo từng fold, mean/std không trọng số (ddof=0) và pooled OOF MAE riêng; hai MAE có thể khác nếu số mẫu fold khác. Mean fold MAE đề xuất làm tiêu chí tuning, pending confirmation.
- Search chỉ trên outer-train folds; không dùng outer validation/test để chọn tham số/mô hình. Ghi candidate count/fit count và giới hạn tài nguyên.

## Artifact và trạng thái

- `temporal_cv_fold_summary.csv`, `temporal_cv_membership.csv`, `temporal_cv_checks.csv`
- `feature_leakage_audit.csv`, `cv_feature_schema_proposal.json`
- `temporal_cv_contract.json`, `temporal_cv_design_report.json`, `step7b_handoff.json`
- 3 PNG trong `outputs/cross_validation/figures/`
- Notebook `notebooks/06_cross_validation_and_tuning.ipynb` chỉ đọc/hiển thị các artifact thiết kế.

Thiết kế kỹ thuật không đồng nghĩa CV đã chạy. `cv_execution_completed=false`, `tuning_completed=false`, `test_evaluated=false`, `academic_acceptance=false`. Điều kiện và xác nhận còn lại nằm trong `step7b_handoff.json`; nhóm cần tự rà soát feature rules, input availability, gap, baseline contract và cách tổng hợp score.

## Bước 7A.1 — Contract đã xác nhận và bàn giao 7B

Nhóm xác nhận dùng 18 candidate features cho CV/tuning: 11 raw inputs và 7 derived features (`hour_sin`, `hour_cos`, `month_sin`, `month_cos`, `is_weekend`, `day_period`, `hour_workingday`). `is_rush_hour` và `is_nonworking_peak` tạm bị loại vì các ngưỡng được lựa chọn sau khi xem `cnt` trên outer-train. `day_period` dùng các khoảng cố định 00–05 night, 06–11 morning, 12–17 afternoon, 18–23 evening. Đây là chính sách cho CV/tuning, không phải lựa chọn đặc trưng cuối cùng; schema 20 và Feature Decision Register Bước 6 không đổi.

Gap được chốt 0 giờ dựa trên giả định nghiên cứu rằng target của giờ đã hoàn tất sẵn có tại origin, không có độ trễ công bố bổ sung, và hiện không có target lag/rolling features. Đây không phải thuộc tính vận hành được xác nhận với nhà cung cấp dữ liệu. Forecast origin được nhóm chốt là 00:00 mỗi ngày validation; mỗi origin phát hành 24 dự đoán giờ liên tục. Với hồi cứu, chỉ timestamp có actual quan sát được mới được chấm điểm; giờ thiếu không được thêm, nội suy hoặc gán 0.

Weather lịch sử là observed weather cho đánh giá hồi cứu; vận hành cần forecast hoặc scenario weather sẵn có tại origin. Vì chưa có nguồn forecast/scenario được xác minh, không tuyên bố kết quả hồi cứu là bằng chứng chất lượng vận hành 24 giờ. Baseline CV trên outer-train có thể tiến hành theo hợp đồng riêng: mỗi baseline fit trên fold-train, không dùng target validation để fit/fallback. `ready_for_baseline_cv=true`; chưa chạy baseline CV. `ready_for_model_cv=false` cho đến khi nguồn weather vận hành được xác định.

Metric contract đã xác nhận: MAE chính; RMSE và R² bổ sung; mean fold MAE không trọng số là tiêu chí tuning; pooled OOF MAE báo riêng; population standard deviation (`ddof=0`); clipping `max(0, raw_prediction)`; không làm tròn trước khi tính; raw predictions dùng cho diagnostics; `random_state=42`. R² không xác định giữ `null` cùng lý do.

Kiểm tra metadata xác nhận năm folds có 44 ngày validation mỗi fold, tổng 220 ngày; 5.280 giờ dự kiến, 5.251 hàng/giờ quan sát và 29 giờ thiếu. Timestamp trong membership chỉ phủ outer-train. Fingerprint tính từ file processed khớp các handoff hiện có. Không đọc target test, không chạy CV, không fit/predict mô hình.

Các hồ sơ mới: `cv_policy_confirmation.json`, `cv_feature_schema_confirmed.json`, `temporal_cv_contract_confirmed.json`, `temporal_cv_confirmation_checks.csv`, `step7b_handoff_confirmed.json`. Kiểm tra có 13 PASS và 6 PENDING; PENDING gồm thiếu snapshot bằng chứng cũ, giả định nhãn chưa xác minh vận hành, bất nhất mô tả weather availability trong audit cũ, nguồn weather vận hành và nghiệm thu học thuật. Audit cũ không bị sửa. `academic_acceptance=false`, Random Forest và Gradient Boosting handoff vẫn PENDING.

## B??c 7B ? Baseline CV ?? th?c hi?n (2026-12-07)

D?ng contract ?? x?c nh?n v? fold membership hi?n c?, kh?ng chia l?i. Ba Baseline ???c fit ??c l?p tr?n t?ng fold train; t?ng 15 fit ? l?n ch?y th?nh c?ng. OOF scoring ch? tr?n timestamp c? target quan s?t, v?i origin quy ??c 00:00/ng?y v? horizon 24 gi?. Baseline gi? nguy?n trong t?ng validation window; kh?ng c?p nh?t theo target validation.

??nh ch?nh: `is_rush_hour` v? `is_nonworking_peak` l? h?m c?a th?ng tin l?ch/gi?, kh?ng c?n forecast weather ?? t?nh. R?i ro audit l? vi?c c?a s? ?? ???c l?a ch?n t? target EDA tr?n outer-train. Hai feature v?n lo?i kh?i ?? xu?t schema CV. File audit 7A kh?ng b? s?a.

K?t qu?, metric, fallback, l?n ch?y v? gi?i h?n ???c ghi trong [`baseline_cv.md`](baseline_cv.md), `outputs/cross_validation/baselines/baseline_cv_report.json` v? `baseline_cv_execution_log.json`. Mean fold MAE l? ti?u ch? ch?nh; population SD (`ddof=0`) v? pooled OOF metrics t?ch ri?ng. Ch? Baseline CV ho?n th?nh; `ml_cv_completed=false`, `ready_for_ml_cv=false`, `test_evaluated=false`, `academic_acceptance=false`.

### Ki?m tra ho?n t?t (2026-12-07)

To?n b? suite: 423 passed, 0 failed, 0 skipped; 21 pytest item m?i, gi? nguy?n 402 node ID tr??c b??c v? kh?ng c? node ID b? m?t. `pip check` s?ch. Notebook 06 ch?y 10/10 code cell tr?n `.venv`, kh?ng error; 12 source cell c? ???c b?o to?n. T?m PNG ???c xem tr?n contact sheet ?? r? b? c?c. SHA-256: 229/229 file b?o v? kh?p. Nh?t k? fit c? 3 attempt v? 30 fit calls t?ch l?y, trong ?? l?n ch?y th?nh c?ng c? 15.

## B??c 7C.1 ? Pipeline Temporal CV 18 ??c tr?ng (2026-12-07)

?? th?m `src/cv_feature_engineering.py`, `src/cv_preprocessing_pipeline.py` v? `src/linear_regression_cv.py`. ??y l? pipeline CV ri?ng; schema B??c 6 v? factory 20 ??c tr?ng kh?ng b? thay ??i. Transformer t?o 11 raw + 7 derived features, b? hai peak flags, encoder/scaler ???c fit theo d? li?u train m? caller truy?n v?o. Synthetic validation ??t 23/23 check; chi ti?t v? gi?i h?n xem [`docs/cv_preprocessing_pipeline.md`](docs/cv_preprocessing_pipeline.md). B??c n?y kh?ng n?p dataset nghi?n c?u, kh?ng ch?y CV nghi?n c?u, kh?ng ??nh gi? test ho?c tuning. Handoff 7B `ready_for_ml_cv=false` ???c gi? nguy?n; readiness h?i c?u ri?ng c? trong `outputs/cross_validation/pipeline/step7c2_handoff.json`, nghi?m thu h?c thu?t v?n false.

### N?n t?ng pipeline cho B??c 7C.1 (2026-12-07)

Pipeline CV ri?ng cho schema 18 ??c tr?ng ???c ki?m tra b?ng d? li?u synthetic: 23/23 checks PASS; 457 test to?n suite passed (34 item m?i, 423 node ID tr??c ?? ???c gi? nguy?n); pip check s?ch; 312/312 SHA-256 b?o v? kh?p. Linear preprocessing fit OneHotEncoder v? StandardScaler trong pipeline c?a fold train; tree preprocessing ?? numeric passthrough. C?c b??c ki?m tra n?y kh?ng ch?y CV nghi?n c?u. Handoff ri?ng ghi `ready_for_retrospective_linear_cv=true`, c?n `ready_for_operational_forecast=false`; h? s? 7B `ready_for_ml_cv=false` kh?ng thay ??i.

### K?t qu? Linear Regression CV ? B??c 7C.2 (2026-12-07)

Linear Regression CV retrospective ?? ch?y tr?n n?m fold outer-train. Pipeline/preprocessing ???c fit ri?ng m?i fold; c? 5 fit th?nh c?ng v? 5.251 OOF observations. Clipped mean-fold MAE 53.520949, pooled OOF MAE 53.515299. M?c gi?m so v?i Hourly Mean kho?ng 15.1%, ch?a ??t 20%; k?t qu? c?ng ch?a th?p h?n Hour ? Workingday Mean. 54/54 integrity checks PASS. Kh?ng d?ng outer validation/test; observed weather v? gi? ??nh label availability v?n gi?i h?n kh? n?ng di?n gi?i v?n h?nh. Ch?a tuning, ch?a ch?y RF/GB CV, ch?a ch?n m? h?nh cu?i; academic acceptance v?n false. Xem [`docs/linear_regression_cv.md`](linear_regression_cv.md).

### Báo cáo Linear Regression CV (Bước 7C.3)

Reporting đọc lại OOF 7C.2 và tính lại metric trên 5 fold cùng pooled OOF, không refit/predict. Clipped mean-fold MAE 53.520949; pooled OOF MAE 53.515299. Chưa đạt mục tiêu giảm 20% so với Hourly Mean; Linear Regression vẫn có MAE cao hơn Hour × Workingday Mean. Notebook 06 chỉ trình bày artifact đã lưu, không thực thi CV. Cả 12 PNG đã được xem trực tiếp; nhãn chồng và chú giải lặp được sửa, bố cục sau sửa đạt kiểm tra. Không chạy Random Forest/Gradient Boosting CV, tuning hoặc test; chưa chọn mô hình cuối; academic acceptance=false.

### Nghiệm thu Linear Regression CV (Bước 7C.4)

Nghiệm thu chỉ đọc xác minh 40 artifact 7C.2–7C.3. Metrics raw/clipped được tính lại từ OOF lưu trữ (5.251 quan sát), theo từng fold và pooled; kết quả khớp với artifact ở `rtol=atol=1e-10`. Baseline predictions, timestamps, actual, clipping, residual/error, fold membership, preprocessing isolation evidence và coefficient-name alignment được đối chiếu. Bảng có 560 coefficient rows; không có estimator được tái dựng. 12 biểu đồ khớp checksum với bằng chứng kiểm tra trực quan 7C.3 nên QA đó được tái sử dụng, không mở hoặc tạo lại hình trong 7C.4. Notebook 06 không sửa và snapshot nguồn 24 cell cũ khớp.

Acceptance có 19 PASS, 0 FAIL, 1 PENDING (academic acceptance); technical acceptance đạt. Toàn suite có 484 passed, 0 failed/skipped, thêm 7 items và giữ nguyên 477 node ID cũ. Handoff 7D cho phép chuẩn bị kỹ thuật Random Forest CV, không cấp readiness chạy CV hay tuning. CV này là retrospective với observed weather; giả định gap=0/label availability chưa xác minh với nhà cung cấp, và không chứng minh forecast 24 giờ có thể vận hành.
# Bổ sung Bước 7D.1 — Random Forest CV

Pipeline Random Forest CV được chuẩn bị riêng với 18 feature đã xác nhận, One-Hot Encoder và numeric/binary passthrough fit theo fold. Không dùng Pipeline 20 feature của Bước 6. `src/random_forest_cv.py` cung cấp factory, fit/predict/evaluate, clipped-MAE scorer và adapter membership metadata sang positional split. Ở bước này chỉ chạy synthetic validation; không chạy CV nghiên cứu.

Tuning proposal gồm 324 tổ hợp, đề xuất 20 candidate và 100 candidate-fold fits cho năm fold; đề xuất chưa được phê duyệt và chưa thực thi. Reference CV và tuning cần được yêu cầu riêng. Readiness kỹ thuật không thay đổi trạng thái handoff lịch sử hoặc `academic_acceptance=false`. Xem `docs/random_forest_cv.md`.

Kiểm thử Bước 7D.1: 32 synthetic checks PASS; 495 pytest items PASS (11 item mới, giữ nguyên 484 node ID), `pip check` sạch và 438/438 checksum file bảo vệ khớp. Không nạp dữ liệu train để fit/predict; các mốc Baseline/Linear Regression chỉ được đọc từ artifact CV đã lưu làm tham chiếu.

### Random Forest reference CV ? B??c 7D.2

B?ng ch?ng reference CV h?i c?u ???c l?u t?i `outputs/cross_validation/random_forest/reference/`. Th?c thi d?ng ??ng 5 fold v? membership hi?n h?nh, m?i fold fit ri?ng tr?n fold train; validation ch? ???c predict/scoring, kh?ng c?p nh?t m? h?nh. T?ng c?ng 5.251 gi? OOF ???c quan s?t; 29 gi? l?ch thi?u ???c gi? thi?u. Forecast origin theo h?p ??ng l? 00:00 m?i ng?y v?i horizon 24 gi?, nh?ng k?t qu? ???c ch?m h?i c?u tr?n nh?ng gi? c? nh?n quan s?t, kh?ng ph?t h?nh ?? d? b?o v?n h?nh v? kh?ng ch?ng minh c? forecast weather s?n t?i origin. Gap=0 d?a tr?n gi? ??nh label availability c?a nh?m, ch?a ???c x?c minh v?i nh? cung c?p. Kh?ng ch?y tuning hay d?ng outer validation/test.

Ki?m tra cu?i 7D.2: 500/500 pytest passed, 0 failed/skipped; 5 item m?i, 495 node ID tr??c ?? ???c gi? nguy?n. `pip check` s?ch. Snapshot 454 protected paths: 449 hash kh?ng ??i, 5 thay ??i ch? l? t?i li?u ???c cho ph?p, 0 ???ng d?n thi?u/ngo?i ph?m vi. Chi ti?t: `outputs/verification/random_forest_cv_7d2_test_inventory.json` v? hai snapshot SHA-256 7D.2.

## Random Forest CV tuning ? B??c 7D.3

Tr?n contract temporal CV ?? ch?t, nh?m cho ph?p t?m ki?m 20 candidate c? ??nh ? 5 folds (100 evaluation) b?ng v?ng l?p tu?n t? c? checkpoint sau t?ng candidate-fold. Kh?ng thay fold membership, gap, schema 18 ??c tr?ng ho?c search space; kh?ng d?ng outer validation/test. M?i prediction gi? raw, clipped theo `max(0, raw)`; clipped mean-fold MAE l? primary metric, population SD `ddof=0`, pooled OOF l? metric b? sung.

K?t qu? v? checkpoint ? `outputs/cross_validation/random_forest/tuning/`. Vi?c CV d?ng c?ng folds ?? x?p h?ng hyperparameters c? selection bias; ?i?m t?t nh?t kh?ng ph?i estimate ??c l?p cu?i c?ng. Weather l? observed trong retrospective scoring, c?n gi? ??nh gap 0/label availability ch?a ???c x?c minh v?n h?nh. Kh?ng c? outer validation, test, final refit ho?c academic acceptance trong b??c n?y.

## Bước 7D.4 — báo cáo RF tuning CV

Báo cáo 7D.4 chỉ đọc OOF/checkpoints, không refit hoặc predict. Một vấn đề serialization được phát hiện trong tuning artifacts: timestamp của OOF/checkpoint biểu diễn row identifier như nanosecond offset; các trường thời gian fold metrics chứa row positions. Khi dựng report, timestamp được nối theo `(fold_id, row_identifier)` với validation membership đã xác nhận; boundary dates dùng fold metadata đã xác minh. Không sửa các artifact nguồn. CV score sau tuning có selection bias; đây vẫn là retrospective evaluation với observed weather, gap=0 theo giả định label availability.

### Nghi?m thu Random Forest CV (7D.5)
L?i serialize timestamp trong tuning OOF/checkpoint ???c x?c minh l? row position b? truy?n v?o `pd.Timestamp(int)` v? th?nh nanosecond t? epoch. Timestamp ch? ???c ph?c h?i trong artifact acceptance khi to?n b? th? t? row identifier kh?p validation membership theo fold v? actual kh?p Reference; kh?ng ch?nh s?a ngu?n l?ch s?. Quy ??c CV v?n retrospective, observed weather, forecast origin 00:00/horizon 24 gi?, gap 0 theo gi? ??nh label availability c?a nh?m. ?i?u n?y kh?ng ch?ng minh operational forecast readiness. Xem acceptance report v? timestamp audit trong th? m?c Random Forest acceptance.

## K?t qu? nghi?m thu k? thu?t 7D.5

?? x?c minh 86 artifact t?ng h?p (9 preparation, 18 reference, 21 tuning summary, 38 reporting) v? 186 file v?t l? t?nh c? 100 checkpoint. L?i timestamp b?t ngu?n t? `pd.Timestamp(int)` di?n gi?i positional `RangeIndex` th?nh nanosecond k? t? epoch; fold boundary c?ng t?ng l?u row position. Acceptance kh?i ph?c metadata ri?ng trong b? nh?/artifact acceptance qua `(fold_id, row_identifier)` ??i chi?u ch?nh x?c membership c? th? t?, sau ?? ??i chi?u actual v?i Reference. To?n b? 100 checkpoint v? 105.020 OOF rows (bao g?m 5.251 d?ng c?a `rf_cv_017`) kh?p row identity, actual, prediction v? sai s?; artifact ngu?n kh?ng b? s?a.

T?o acceptance manifest, checks, timestamp alignment audit, recovery report, final report v? handoff. 20 PNG ?? ???c xem qua contact sheet; 10 h?nh quan tr?ng c?ng ???c m? ri?ng. Notebook 06 kh?ng ??i n?n t?i s? d?ng b?ng ch?ng 23/23 code cells th?nh c?ng. Regression tests timestamp d?ng fixture synthetic. Full suite: 532 passed, 0 failed, 0 skipped; 8 item m?i, b?o to?n 524 node ID c?. `pip check` s?ch. Handoff ch? cho ph?p chu?n b? Gradient Boosting CV khi ki?m tra k? thu?t v? SHA ??t; kh?ng cho ph?p ch?y CV/tuning. `academic_acceptance=false`; kh?ng d?ng outer validation/test, kh?ng refit v? kh?ng fit/predict nghi?n c?u trong 7D.5.

C?c gi?i h?n c?n l?i: candidate selection tr?n c?ng CV folds c? selection bias; weather l? quan s?t l?ch s?; gap=0 ph? thu?c gi? ??nh label availability c?a nh?m; schema 18 ??c tr?ng ch?a ph?i feature selection cu?i; tuned feature importance kh?ng c? do kh?ng refit; ch?a c? nghi?m thu h?c thu?t ho?c operational readiness.

### Chuẩn bị Gradient Boosting CV — Bước 7E.1

Pipeline Gradient Boosting CV dùng schema 18 đặc trưng đã xác nhận, preprocessing tree fit theo fold và helper timestamp từ metadata datetime có provenance; không sử dụng integer row position như thời gian. Search space có 1.944 tổ hợp; proposal 30 candidate chỉ là đề xuất tất định, chưa được phê duyệt. Research CV/tuning chưa thực hiện. Xem `docs/gradient_boosting_cv.md` và artifact trong `outputs/cross_validation/gradient_boosting/preparation/`.

## K?t qu? Gradient Boosting Reference CV ? B??c 7E.2

M?t Reference CV h?i c?u ?? ch?y tr?n 5 fold outer-train ?? ch?t, gap=0 theo gi? ??nh label availability, origin 00:00 m?i ng?y v? horizon 24 gi?. D?ng schema CV 18 ??c tr?ng, preprocessing tree ???c fit ri?ng trong t?ng fold; s? transformed columns quan s?t l?n l??t 109/110/113/114/114. Ch? c?c gi? c? target quan s?t ???c ch?m ?i?m, kh?ng ?i?n gi? thi?u. Prediction d?ng observed historical weather n?n kh?ng ch?ng minh kh? n?ng d?ng weather forecast v?n h?nh t?i origin.

Clipped mean-fold MAE=50.175686; population SD=11.600467; pooled OOF MAE/RMSE/R?=50.189490/74.119654/0.713501. OOF g?m 5.251 quan s?t. Xem fold metrics, summary, checkpoint v? integrity checks d??i `outputs/cross_validation/gradient_boosting/reference/`. ??y l? ??nh gi? CV h?i c?u, kh?ng g?m outer validation/test, tuning hay l?a ch?n cu?i c?ng. Gap=0 v?n d?a tr?n gi? ??nh label availability c?a nh?m; schema 18 ch?a ph?i feature selection cu?i c?ng.

### Gradient Boosting tuning tr?n temporal CV (7E.3)

Proposal 30 candidate ?? kh?a ???c ??nh gi? tr?n c?ng 5 expanding-window fold c?a outer-train; 5.251 observed validation hours m?i candidate. Pipeline 18 ??c tr?ng v? preprocessing ???c fit ri?ng theo fold. Primary ranking l? mean fold clipped MAE, tie-break b?ng population SD, pooled OOF MAE r?i candidate ID. Tuning t?o 145 fit/predict m?i v? reuse 5 Reference checkpoint; kh?ng d?ng outer validation/test v? kh?ng refit candidate ??u b?ng. Best searched candidate c? MAE 47.476564 (mean-fold), 47.494672 (pooled). ??y l? retrospective scoring v?i observed weather; kh?ng ch?ng minh kh? n?ng v?n h?nh forecast 24 gi?. Gap=0 ph? thu?c gi? ??nh label availability, schema 18 ch?a ph?i feature selection cu?i, v? x?p h?ng tr?n c?ng folds c? selection bias. Chi ti?t v? OOF artifacts ? `outputs/cross_validation/gradient_boosting/tuning/` v? `docs/gradient_boosting_tuning.md`.
T?i l?n c?p nh?t 7E.3, protected SHA-256 kh?p ph?m vi 760 ???ng d?n: 755 kh?ng ??i, 5 t?i li?u ???c ph?p c?p nh?t, kh?ng thi?u ho?c thay ??i ngo?i ph?m vi.


## B??c 7E.4 ? B?o c?o Gradient Boosting CV

B?o c?o ???c t?ng h?p t? OOF, checkpoint v? c?c h? s? ?? l?u ? 7E.2?7E.3; b??c n?y kh?ng fit ho?c predict l?i m? h?nh. K?t qu? c? 30 candidate, 157.530 OOF rows, 18 b?ng CSV ph?n t?ch, 2 CSV manifest v? 18 bi?u ?? PNG 300 DPI. `gb_cv_023` ??ng ??u theo mean-fold clipped MAE 47,476564 rides/hour; kho?ng c?ch t?i candidate th? hai l? 0,059758. ??y l? best searched candidate tr?n c?ng n?m fold, kh?ng ph?i m? h?nh cu?i. T?m ph??ng ph?p ???c ??i chi?u tr?n 5.251 quan s?t OOF.

Notebook 06 c? 54 cell (28 code cells), ch?y th?nh c?ng 28/28 b?ng project `.venv`; 48 cell ngu?n tr??c ?? ???c gi? nguy?n. Full suite: 571 passed, 0 failed, 0 skipped; 5 node ID m?i v? to?n b? 566 node ID c? ???c gi?. `pip check` s?ch. Chi ti?t ? `outputs/cross_validation/gradient_boosting/reporting/` v? snapshot trong `outputs/verification/gradient_boosting_cv_7e4_*`. Kh?ng d?ng outer validation/test; `academic_acceptance=false`.

### Nghiệm thu Gradient Boosting CV — 7E.5
OOF Reference và 30 candidates đã được tính lại, sai số tuyệt đối lớn nhất bằng 0; timestamp được đối chiếu theo fold và row identifier. Handoff 7F vẫn chưa sẵn sàng vì report 7E.4 nhầm 300 dòng metric raw/clipped thành 300 logical evaluations; execution log và checkpoint/reuse evidence cho thấy 150 candidate-fold evaluations. Chi tiết và giới hạn tại `docs/gradient_boosting_cv_acceptance.md`. Không dùng outer validation/test và không chạy lại nghiên cứu.


## Chuy?n ti?p sang chu?n b? l?a ch?n m? h?nh (7F.1)

B??c 7F.1 ch? t?ng h?p metrics CV ?? l?u cho t?m baseline/model configurations v? ?? xu?t quy tr?nh ??nh gi? outer validation; kh?ng ch?y ??nh gi? m?i. Outer validation t?ng ???c s? d?ng ? B??c 6 n?n kh?ng ph?i holdout ch?a t?ng quan s?t. Handoff hi?n ch?a cho ph?p evaluation. Tuning ranking c? selection bias do c?ng n?m folds ???c d?ng ?? x?p candidate. Xem [docs/final_model_selection.md](final_model_selection.md).

B?ng ch?ng th?c thi ph?n chu?n b? 7F.1: 610 pytest passed, 0 failed/skipped; 15 item m?i, gi? ?? 595 node ID c?; `pip check` s?ch. T?m ki?m tra k? thu?t PASS, kh?ng FAIL; ba quy?t ??nh h?c thu?t/eligibility c?n PENDING.
