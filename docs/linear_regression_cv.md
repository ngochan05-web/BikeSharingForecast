# Linear Regression trong Temporal CV

## Ph?m vi

B??c 7C.2 th?c hi?n retrospective temporal cross validation tr?n outer-train theo ??ng n?m expanding-window folds ?? x?c nh?n. M?i fold t?o m?t Linear Regression pipeline m?i g?m CV Feature Engineering 18 ??c tr?ng, OneHotEncoder `handle_unknown="ignore"`, StandardScaler cho 8 numerical features v? `LinearRegression(fit_intercept=True, positive=False)`. Pipeline ???c fit m?t l?n tr?n fold train; fold validation ch? ???c transform/predict. Kh?ng d?ng outer validation ho?c test.

D? li?u ???c ??c t? `data/processed/hour_cleaned.csv` v?i gi?i h?n 10.437 d?ng outer-train. SHA-256 to?n file x?c nh?n fingerprint `e9214426e557b2696f76a13d94da75d1e30284c0a52a364b68e1dc96b1b835c1`. Outer-train k?o d?i t? 2011-01-01 00:00 ??n 2012-03-15 23:00. N?m membership gi? nguy?n: fold train l?n l??t 5.186, 6.226, 7.281, 8.336 v? 9.386 d?ng; validation l?n l??t 1.040, 1.055, 1.055, 1.050 v? 1.051 d?ng. Gap=0 theo gi? ??nh label availability do nh?m x?c nh?n.

??y l? retrospective scoring v?i observed weather l?ch s?; kh?ng ch?ng minh c? th? t?o forecast th?i ti?t t?i forecast origin. Ch? ch?m c?c timestamp actual c? m?t, kh?ng n?i suy 29 gi? thi?u trong c?c validation windows. M?i model ???c gi? c? ??nh trong validation c?a fold.

## K?t qu? CV

| Fold | Train rows | Validation rows | Raw MAE | Raw RMSE | Raw R? | Clipped MAE | Clipped RMSE | Clipped R? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5,186 | 1,040 | 51.095174 | 71.738561 | 0.770324 | 50.821217 | 71.682226 | 0.770684 |
| 2 | 6,226 | 1,055 | 58.670829 | 75.753414 | 0.731531 | 55.260976 | 74.507733 | 0.740288 |
| 3 | 7,281 | 1,055 | 38.005231 | 53.891472 | 0.790434 | 36.920540 | 53.531768 | 0.793222 |
| 4 | 8,336 | 1,050 | 67.862444 | 81.240737 | 0.488163 | 53.446520 | 72.221255 | 0.595504 |
| 5 | 9,386 | 1,051 | 82.342324 | 99.166502 | 0.567703 | 71.155495 | 94.436390 | 0.607959 |

| Policy | Mean fold MAE | Population SD MAE | Mean fold RMSE | Population SD RMSE | Mean fold R? | Population SD R? | Pooled OOF MAE | Pooled OOF RMSE | Pooled OOF R? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 59.595201 | 15.000071 | 76.358137 | 14.632283 | 0.669631 | 0.119903 | 59.594282 | 77.742005 | 0.684814 |
| Clipped | 53.520949 | 10.925865 | 73.275874 | 12.982808 | 0.701531 | 0.083293 | 53.515299 | 74.409543 | 0.711256 |

Mean fold MAE l? metric ch?nh; SD l? population SD (`ddof=0`). Pooled metrics ???c t?nh tr?c ti?p tr?n to?n b? 5.251 OOF observations. R? kh?ng x?c ??nh ???c l?u `null` c?ng l? do; m?i fold trong l?n ch?y n?y ??u c? R? x?c ??nh. Prediction kh?ng ???c l?m tr?n tr??c khi t?nh metric.

## So s?nh v?i Baseline CV

| Ph?m vi | Baseline | Baseline MAE | Linear Regression clipped MAE | MAE improvement |
|---|---|---:|---:|---:|
| Mean fold | Global Mean | 109.282923 | 53.520949 | 51.025332% |
| Mean fold | Hourly Mean | 63.067595 | 53.520949 | 15.137164% |
| Mean fold | Hour ? Workingday Mean | 48.917017 | 53.520949 | -9.411720% |
| Pooled OOF | Global Mean | 109.255374 | 53.515299 | 51.018154% |
| Pooled OOF | Hourly Mean | 63.043438 | 53.515299 | 15.113610% |
| Pooled OOF | Hour ? Workingday Mean | 48.880744 | 53.515299 | -9.481351% |

Ng??ng gi?m 20% so v?i Hourly Mean l? MAE 50.454076 theo mean fold v? 50.434750 theo pooled OOF. Linear Regression kh?ng ??t hai ng??ng n?y. MAE c?a n? th?p h?n Hourly Mean, nh?ng cao h?n Hour ? Workingday Mean trong c? hai ph?p t?ng h?p. ??y l? k?t qu? m? t? c?a l?n CV n?y, kh?ng ph?i l?a ch?n m? h?nh cu?i.

## Preprocessing v? diagnostics

| Fold | Transformed features | Ma tr?n train/validation | Unknown category rows theo feature | Fit (s) | Predict validation (s) |
|---|---:|---|---|---:|---:|
| 1 | 109 | CSR float64, 5,186?109 / 1,040?109 | `mnth`: 501 | 0.088616 | 0.018199 |
| 2 | 110 | CSR float64, 6,226?110 / 1,055?110 | `season`: 1,031; `mnth`: 839 | 0.044477 | 0.017475 |
| 3 | 113 | CSR float64, 7,281?113 / 1,055?113 | `mnth`: 432 | 0.046498 | 0.017396 |
| 4 | 114 | CSR float64, 8,336?114 / 1,050?114 | Kh?ng c? | 0.052893 | 0.018137 |
| 5 | 114 | CSR float64, 9,386?114 / 1,051?114 | Kh?ng c? | 0.052967 | 0.017796 |

Category l? ???c OneHotEncoder b? qua theo contract. Encoder categories ???c so v?i category trong fold train; scaler mean/variance ???c so v?i th?ng k? population c?a numerical features trong fold train. Tr?ng th?i encoder/scaler kh?ng ??i sau prediction validation. M?i fold c? feature names v? coefficient count kh?p; t?ng c?ng 560 h? s? qua n?m estimator. Kh?ng c? fit warning.

C? 858 raw prediction ?m trong 5.251 OOF rows; clipping thay ??i 858 gi? tr?. Clipped prediction d?ng ?? so s?nh ch?nh.

## T?i l?p, artifacts v? tr?ng th?i

Entry point nghi?n c?u: `python -m src.linear_cv_experiment --run-cv`. Entry point m?c ??nh ch? in tr?ng th?i. L?n ch?y th?nh c?ng c? 5 fit v? 5 predict calls; fit t?ng c?ng kho?ng 0.285451 gi?y, prediction validation kho?ng 0.089002 gi?y. Execution log gi? c? hai attempt: l?n ??u d?ng sau 1 fit v? 1 predict do diagnostics truy?n raw 11 c?t v?o ColumnTransformer; ?? s?a ?? ?i qua feature-engineering pipeline r?i ch?y ho?n t?t 5 fold. T?ng ho?t ??ng qua c?c attempt l? 6 fit v? 6 predict; c?c metrics/artifacts cu?i ch? l?y t? attempt ho?n th?nh.

Artifact CSV v? JSON ? `outputs/cross_validation/linear_regression/`. G?m fold metrics, summary metrics, OOF predictions, prediction/preprocessing diagnostics, encoder categories, unknown categories, scaler statistics, transformed feature names, baseline comparison, target assessment, coefficients, training diagnostics, integrity checks, execution log, training report v? `step7c3_handoff.json`. OOF artifact c? 5.251 timestamp duy nh?t. C? 54/54 integrity checks PASS; metric ???c t?nh l?i t? artifact OOF kh?p trong `rtol=atol=1e-10`.

To?n suite ??t 471 passed, 0 failed, 0 skipped; 14 pytest items m?i, 457 node ID c? ???c gi? nguy?n. `pip check` s?ch. SHA-256: 387/387 file t?n t?i t? tr??c kh?ng ??i.

CV h?i c?u Linear Regression ho?n t?t v? k? thu?t v? artifacts s?n s?ng cho b??c reporting k? ti?p m? kh?ng c?n fit l?i. `operational_readiness=false`, ch?a ch?y Random Forest/Gradient Boosting CV, ch?a tuning, ch?a ??nh gi? test, ch?a ch?n m? h?nh cu?i v? `academic_acceptance=false`. Nh?m c?n t? ki?m ch?ng k?t qu?, ho?n thi?n nh?n ??nh v? gi?i th?ch m?/gi? ??nh; t?i li?u n?y kh?ng thay th? nghi?m thu h?c thu?t.

### Bước 7C.3 — Báo cáo và trực quan hóa

Các bảng reporting gồm method comparison (5 dòng), fold analysis (5), clipping (6), stability (5), residual summary (12), preprocessing (5), coefficient stability (560 dòng feature-fold) và observation prompts (16). Metric được tính lại từ OOF artifact với tolerance `rtol=atol=1e-10`; Baseline OOF được đối chiếu riêng. Hệ số vắng ở fold được để thiếu, không điền 0; hệ số numeric dùng scaler riêng của từng fold. Notebook 06 được mở rộng từ 24 lên 36 cell và chạy thành công 17/17 code cell bằng `.venv`; source 24 cell cũ được bảo toàn. Cả 12 PNG có metadata hợp lệ và đã được kiểm tra trực quan. Reporting checks: 70 PASS, 0 FAIL, 0 PENDING. Toàn suite đạt 477 passed, 0 failed/skipped; 471 node ID cũ được giữ, thêm 6; `pip check` sạch. SHA-256: 403/404 file bảo vệ khớp; thay đổi duy nhất là Notebook 06 trong phạm vi cho phép, không có file thiếu hoặc thay đổi ngoài phạm vi. Không fit/predict lại, không dùng outer validation/test, không tuning hoặc chọn mô hình cuối.

### Bước 7C.4 — Nghiệm thu kỹ thuật và bàn giao (2026-12-07)

Nghiệm thu xác minh 40 artifact nguồn từ inventory thực tế (23 CSV, 5 JSON, 12 PNG), không ghi đè artifact nghiên cứu. Tạo `linear_cv_artifact_manifest.csv`, `linear_cv_acceptance_checks.csv`, `linear_cv_final_report.json` và `step7d_handoff.json`. OOF metrics được tính lại từ 5.251 rows: clipped mean-fold MAE 53.5209494169 (population SD 10.9258645451), pooled OOF MAE 53.5152990560; raw pooled MAE 59.5942818724. Các metric khớp artifact theo `rtol=atol=1e-10`. Có 858 prediction âm, và clipping đổi 858 giá trị. Không tính lại train metrics từ prediction đã lưu.

Fold membership và Baseline alignment khớp; preprocessing isolation được xác minh qua diagnostics/tests đã lưu, không tuyên bố kiểm tra estimator đã fit vì estimator không được lưu. Coefficient table có 560 dòng finite và khớp transformed feature names theo fold. 12 PNG giữ nguyên checksum so với artifact đã QA trực quan ở 7C.3; bằng chứng được tái sử dụng. Notebook 06 không đổi (36 cell, 17 code, không error; 24 source cell cũ được bảo toàn).

Acceptance: 19 PASS, 0 FAIL, 1 PENDING (academic acceptance). Toàn suite: 484 passed, 0 failed, 0 skipped; thêm 7 test item, giữ 477 node ID cũ; `pip check` sạch. Technical acceptance đạt, nhưng operational readiness và academic acceptance vẫn false. Handoff cho phép chuẩn bị kỹ thuật Random Forest CV (`ready_for_random_forest_cv_preparation=true`), không xác nhận sẵn sàng thực thi CV (`ready_for_random_forest_cv_execution=false`). Không refit/predict, không CV lại, không dùng outer validation/test, không chọn mô hình cuối.
