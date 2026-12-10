# Random Forest hyperparameter tuning ? B??c 7D.3

## Ph?m vi v? ph??ng ph?p

Nh?m cho ph?p d?ng schema CV 18 ??c tr?ng, 5 fold temporal expanding-window ?? kh?a v? ??ng danh s?ch 20 candidate c?a proposal 7D.1. V?ng l?p candidate-fold ch?y tu?n t?; m?i fold t?o pipeline Random Forest m?i, preprocessing v? estimator ch? fit tr?n fold train. C?u h?nh c? ??nh: `criterion="squared_error"`, `bootstrap=True`, `random_state=42`, `n_jobs=2`. Search space ch? g?m `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`; kh?ng ch?y to?n b? 324 t? h?p.

C?ch th?c thi l? explicit candidate-fold loop, kh?ng ph?i `RandomizedSearchCV.fit`. Checkpoint JSON ???c ghi nguy?n t? sau m?i evaluation; resume x?c minh checksum v? c?c fingerprint dataset/contract/membership/proposal/schema/policy r?i b? qua checkpoint h?p l?. Kh?ng gi? estimator trong b? nh? sau khi thu th?p diagnostics. Kh?ng d?ng outer validation ho?c test, kh?ng refit candidate t?t nh?t.

Primary: clipped mean-fold MAE kh?ng tr?ng s?. Population standard deviation d?ng `ddof=0`. Pooled OOF MAE/RMSE/R? l? metric b? sung, kh?ng d?ng thay ti?u ch? ch?n. Clipping l? `max(0, raw_prediction)`; kh?ng l?m tr?n tr??c khi t?nh metric.

## K?t qu? th?c thi

| Ch? s? | K?t qu? |
|---|---:|
| Candidate / fold | 20 / 5 |
| Candidate-fold h?p l? | 100 |
| OOF rows m?i candidate | 5.251 |
| T?ng OOF rows | 105.020 |
| Fit/predict th?nh c?ng trong l?n ch?y nghi?n c?u | 100 / 100 |
| Fit/predict calls cumulative g?m m?t attempt l?i | 101 / 101 |
| Fit time th?nh c?ng c?ng d?n | 957,971 gi?y |
| Predict time th?nh c?ng c?ng d?n | 6,246 gi?y |
| Prediction ?m / b? clipping thay ??i | 0 / 0 |
| K?t qu? checkpoint h?p l? | 100 |

Candidate ??ng ??u theo primary metric l? `rf_cv_017`: `n_estimators=100`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=0.5`. Metrics clipped: mean-fold MAE 47.440637; population SD MAE 16.231131; min/max fold MAE 30.246876/75.096503; mean-fold RMSE 71.528622; mean-fold R? 0.692607. Pooled OOF MAE/RMSE/R? l? 47.461034/74.337188/0.711817.

Top 5 theo ??ng th? t? x?p h?ng:

| Rank | Candidate | C?y | max_depth | min_split | min_leaf | max_features | Mean-fold MAE | SD MAE | Pooled MAE |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | rf_cv_017 | 100 | None | 2 | 1 | 0,50 | 47.440637 | 16.231131 | 47.461034 |
| 2 | rf_cv_010 | 200 | None | 10 | 1 | 0,75 | 47.463655 | 15.663165 | 47.485781 |
| 3 | rf_cv_016 | 200 | 20 | 2 | 1 | 0,50 | 47.510600 | 16.298927 | 47.531313 |
| 4 | rf_cv_002 | 300 | None | 2 | 2 | 0,50 | 47.561239 | 15.917848 | 47.581794 |
| 5 | rf_cv_005 | 200 | 30 | 5 | 2 | 0,75 | 47.818345 | 15.722373 | 47.840516 |

So v?i RF Reference (mean-fold MAE 48.192181), `rf_cv_017` gi?m MAE 1.5595%, RMSE gi?m 1.068298 v? mean-fold R? t?ng 0.008417; population SD MAE t?ng 0.298985. So v?i Hourly Mean (mean-fold MAE 63.067595), MAE gi?m 24.7781%; ng??ng gi?m 20% l? 50.454076. Pooled OOF MAE gi?m 24.7169% so v?i Hourly Mean v? th?p h?n threshold 50.434750. Candidate c?ng th?p h?n Hour ? Workingday Mean mean-fold MAE 48.917017 kho?ng 3.0181%, v? th?p h?n Linear Regression CV mean-fold MAE 53.520949 kho?ng 11.3606%. ??y l? m? t? c?c fold ?? d?ng trong search, kh?ng ph?i ??nh gi? ??c l?p cu?i.

Candidate `rf_cv_017` c? transformed feature count 109?114 gi?a folds; t?t c? matrix l? CSR sparse float64. Mean tree depth g?p theo fold l? 31.788 (min to?n c?y 25, max 43); mean node count/tree 8.775,372; mean leaf count/tree 4.388,186. ??y l? diagnostics c?u h?nh, kh?ng ph?i k?t lu?n v? overfitting ho?c quan h? nh?n qu?.

## L?i, attempts v? ki?m ch?ng

Attempt ??u c?a `rf_cv_001`/fold 1 fit v? predict xong nh?ng l?i khi code g?i `.ravel()` tr?n `estimators_` v?n l? list ? scikit-learn. L?i ???c ghi; c?ch tr?ch c?y ???c ??i sang chu?n h?a list/array, sau ?? candidate-fold ???c ch?y l?i m?t l?n v? checkpoint h?p l? ???c t?o. M?t l?n t?ng h?p ti?p theo g?p l?i ?nh x? kh?a MAE/RMSE; l?n k? ti?p l?i g?i `.to_dict()` tr?n dictionary. C? hai l?i ? b??c reporting, ???c s?a v? artifact ???c d?ng l?i b?ng c?ch ??c 100 checkpoint, kh?ng fit/predict nghi?n c?u th?m. Nh?t k? gi? 5 attempt ID duy nh?t, m?t candidate-fold failure v? c?c l?n checkpoint reuse. T?ng cumulative fit/predict calls 101; th?nh c?ng 100 evaluation.

Ki?m tra artifact: 15 CSV v? 6 JSON ??c ???c; 46/46 checks PASS; 100 checkpoint digest h?p l?; 100 fold metrics t?nh l?i t? OOF kh?p v?i sai s? l?n nh?t 0. OOF row formulas, clipping, uniqueness, scope, strict JSON v? handoff ???c x?c minh. To?n suite 517 passed, 0 failed/skipped; 17 test m?i; 500 node ID c? gi? nguy?n. `pip check` kh?ng c? l?i. Snapshot checksum tr??c b??c c? 478 t?p, sau v?n 478/478 kh?p tr??c khi t?i li?u ???c c?p nh?t; snapshot sau c?p nh?t ghi ri?ng ? `outputs/verification/random_forest_cv_7d3_protected_sha256_after.json`.

## Artifacts v? tr?ng th?i b?n giao

T?o 15 CSV v? 6 JSON trong `outputs/cross_validation/random_forest/tuning/`, c?ng 100 checkpoint d??i `checkpoints/`. JSON report, best parameters v? `step7d4_handoff.json` ghi `outer_validation_evaluated=false`, `test_evaluated=false`, `final_model_selected=false`, `final_model_refitted=false`, `operational_readiness=false`, `academic_acceptance=false`. `ready_for_random_forest_tuning_reporting=true`; reporting kh?ng y?u c?u refit/predict. ?i?u n?y ch? cho ph?p ti?p t?c b??c reporting theo quy tr?nh, kh?ng t? ch?n m? h?nh cu?i.

## Gi?i h?n v? ph?n nh?m c?n ho?n thi?n

- Candidate ranking tr?n c?ng CV folds c? selection bias; best CV score kh?ng ph?i estimate ??c l?p cu?i c?ng.
- C?c fold d?ng observed weather trong retrospective scoring; ch?a ch?ng minh forecast weather c? s?n t?i forecast origin.
- Gap 0 d?a tr?n gi? ??nh label availability ?? ???c nh?m x?c nh?n, ch?a ki?m ch?ng v?i nh? cung c?p/v?n h?nh.
- Nh?m c?n t? r? so?t candidate ranking, m?c bi?n ??ng theo fold, ? ngh?a ?ng d?ng v? gi?i th?ch l?a ch?n m? h?nh; ch?a c? final model, outer-validation evaluation hay academic acceptance.
- Kh?ng c? bi?u ?? ho?c notebook m?i ? 7D.3 theo ??ng ph?m vi; ph?n reporting ti?p theo ch?a th?c hi?n trong b??c n?y.

## Bước 7D.4 — tổng hợp kết quả tuning

Báo cáo 7D.4 giữ nguyên ranking 20 candidate và success criteria. So sánh chính dùng clipped mean fold MAE; pooled metrics là bổ sung. Kết quả tốt nhất có MAE thấp hơn Reference nhưng population SD cao hơn, nên không kết luận độ ổn định cải thiện. Search score có thể lạc quan do selection bias. Một số cột timestamp/boundary của tuning OOF/checkpoint/fold artifacts có lỗi serialization; report đối chiếu với membership và Reference fold metadata trong bộ nhớ, không sửa nguồn. Chi tiết xem `docs/random_forest_cv_reporting.md`.

### Ki?m tra nghi?m thu 7D.5
Danh s?ch 20 candidate, 100 candidate-fold evaluation v? 100 checkpoint ???c ki?m tra t? artifact ?? l?u; kh?ng ch?y l?i search. L?i timestamp ???c x?c minh theo row identifier v? fold membership, kh?ng d?ng s? d?ng l?m b?ng ch?ng duy nh?t. `rf_cv_017` v?n ch? l? best searched candidate tr?n c?ng folds, c? selection bias v? kh?ng ph?i final model. Xem `outputs/cross_validation/random_forest/acceptance/`.

## K?t qu? nghi?m thu k? thu?t 7D.5

?? x?c minh 86 artifact t?ng h?p (9 preparation, 18 reference, 21 tuning summary, 38 reporting) v? 186 file v?t l? t?nh c? 100 checkpoint. L?i timestamp b?t ngu?n t? `pd.Timestamp(int)` di?n gi?i positional `RangeIndex` th?nh nanosecond k? t? epoch; fold boundary c?ng t?ng l?u row position. Acceptance kh?i ph?c metadata ri?ng trong b? nh?/artifact acceptance qua `(fold_id, row_identifier)` ??i chi?u ch?nh x?c membership c? th? t?, sau ?? ??i chi?u actual v?i Reference. To?n b? 100 checkpoint v? 105.020 OOF rows (bao g?m 5.251 d?ng c?a `rf_cv_017`) kh?p row identity, actual, prediction v? sai s?; artifact ngu?n kh?ng b? s?a.

T?o acceptance manifest, checks, timestamp alignment audit, recovery report, final report v? handoff. 20 PNG ?? ???c xem qua contact sheet; 10 h?nh quan tr?ng c?ng ???c m? ri?ng. Notebook 06 kh?ng ??i n?n t?i s? d?ng b?ng ch?ng 23/23 code cells th?nh c?ng. Regression tests timestamp d?ng fixture synthetic. Full suite: 532 passed, 0 failed, 0 skipped; 8 item m?i, b?o to?n 524 node ID c?. `pip check` s?ch. Handoff ch? cho ph?p chu?n b? Gradient Boosting CV khi ki?m tra k? thu?t v? SHA ??t; kh?ng cho ph?p ch?y CV/tuning. `academic_acceptance=false`; kh?ng d?ng outer validation/test, kh?ng refit v? kh?ng fit/predict nghi?n c?u trong 7D.5.

C?c gi?i h?n c?n l?i: candidate selection tr?n c?ng CV folds c? selection bias; weather l? quan s?t l?ch s?; gap=0 ph? thu?c gi? ??nh label availability c?a nh?m; schema 18 ??c tr?ng ch?a ph?i feature selection cu?i; tuned feature importance kh?ng c? do kh?ng refit; ch?a c? nghi?m thu h?c thu?t ho?c operational readiness.
