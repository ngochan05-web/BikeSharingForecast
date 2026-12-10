# Gradient Boosting Temporal CV Tuning ? B??c 7E.3

## Ph?m vi

B??c 7E.3 th?c hi?n tuning theo ??ng proposal 30 candidate ?? ??ng b?ng t?i B??c 7E.1, tr?n 5 fold temporal ?? x?c nh?n. Search space c? 1.944 c?u h?nh; kh?ng m? r?ng hay l?y m?u l?i proposal. Ranking d?ng mean fold clipped MAE t?ng d?n, sau ?? population SD MAE, pooled OOF MAE v? candidate ID. Kh?ng s? d?ng outer validation ho?c test, kh?ng refit candidate ??ng ??u, kh?ng ch?n m? h?nh cu?i v? kh?ng th?c hi?n h?c thu?t acceptance.

Dataset fingerprint l? `e9214426e557b2696f76a13d94da75d1e30284c0a52a364b68e1dc96b1b835c1`. CV ch? ??c 10.437 h?ng outer-train; d?ng 18 feature ?? x?c nh?n, preprocessing tree fit ri?ng theo fold, OneHotEncoder `handle_unknown="ignore"`, numeric/binary passthrough. D?ng 5 expanding-window folds, gap=0 theo gi? ??nh label availability c?a nh?m, forecast origin 00:00 m?i ng?y v? horizon 24 gi?. Weather trong CV l? weather quan s?t l?ch s?, kh?ng ph?i forecast weather v?n h?nh.

## C?u h?nh v? th?c thi

Candidate proposal fingerprint: `1a38b2bacb91048603be396228ec5ce200558180914f9b2501c822cf845b6ac3`. Ranking policy ???c ghi v?o `gradient_boosting_tuning_authorization.json` tr??c fit; handoff 7E.2 l?ch s? kh?ng b? s?a. T?i s? d?ng 5 Reference checkpoint sau khi ki?m tra config/dataset/contract/proposal fingerprint, fold membership, row ID, timestamp, actual, prediction, metrics, checksum v? runtime provenance. T?o 145 fit/predict m?i cho 29 candidate c?n l?i; t?ng 150 logical candidate-fold evaluations. Kh?ng c? research fit/predict th?t b?i. C? m?t l?i t?ng h?p sau fit do c?t prediction tham chi?u ch?a chu?n h?a v? m?t l?i Windows `PermissionError` khi thay execution log trong l?n checkpoint-only resume; c? hai ???c x? l? m? kh?ng fit/predict l?i. B?o c?o cu?i ???c d?ng t? checkpoint ?? x?c minh. Chi ti?t n?m trong `gradient_boosting_tuning_execution_log.json`.

C?u h?nh ??ng ??u theo proposal l? `gb_cv_023`: `n_estimators=300`, `learning_rate=0.1`, `max_depth=4`, `min_samples_split=2`, `min_samples_leaf=1`, `subsample=0.8`, `max_features=None`; c?c tham s? c? ??nh l? `loss="squared_error"`, `random_state=42`, `n_iter_no_change=None`, `warm_start=False`. ??y l? best searched candidate tr?n ch?nh 5 fold d?ng ?? x?p h?ng, kh?ng ph?i m? h?nh cu?i v? k?t qu? kh?ng ph?i ??c l??ng ??c l?p.

## K?t qu? CV

Best searched candidate c? mean fold clipped MAE 47.476564, population SD 18.429065, pooled OOF MAE 47.494672, pooled RMSE 72.670214 v? pooled R? 0.724597. Fold MAE l?n l??t l? 29.334082, 40.127241, 31.430141, 58.376788 v? 78.114569. Raw prediction c? 320 gi? tr? ?m ???c clip th?nh 0; kh?ng l?m tr?n tr??c metrics.

Candidate n?y gi?m mean fold MAE 24.721144% so v?i Hourly Mean, 2.944686% so v?i Hour ? Workingday Mean, v? 5.379343% so v?i Gradient Boosting Reference. So v?i Random Forest Tuned, mean fold MAE cao h?n 0.075730% (improvement ?m); ch?nh l?ch nh? n?y kh?ng ch?ng minh kh?c bi?t th?ng k?. C? 18/30 candidate ??t m?c ti?u gi?m MAE 20% theo c? mean-fold v? pooled OOF. K?t qu? kh?ng kh?ng ??nh candidate ??ng ??u th?ng m?i ph??ng ph?p hay l? m? h?nh cu?i.

## Artifacts v? ki?m tra

15 CSV g?m candidate list, fold/summary metrics, ranking, OOF predictions, prediction/preprocessing/model/runtime diagnostics, Baseline/model comparisons, target assessment, checkpoint inventory, execution attempts v? integrity checks. C? 6 JSON g?m authorization, configuration, execution log, best parameters, report v? handoff. Th? m?c checkpoint c? 145 candidate checkpoint v? 5 reuse record. OOF c? 157.530 d?ng; independently recomputed metrics kh?p, sai s? l?n nh?t trong c?c MAE ki?m tra l? 0. Timestamp, actual, forecast origin, row identity, clipping v? residual ???c ??i chi?u v?i membership/Baseline OOF. Integrity checks: 37 PASS, 0 FAIL, 0 PENDING.

To?n suite: 566 passed, 0 failed, 0 skipped; c? 6 test item m?i v? gi? nguy?n 560 node ID c?. `pip check` kh?ng ph?t hi?n dependency l?i. Snapshot inventory t?i `outputs/verification/gradient_boosting_cv_7e3_test_inventory.json`.

## Gi?i h?n v? b?n giao

Candidate ???c x?p h?ng tr?n c?ng CV folds d?ng ?? b?o c?o hi?u n?ng n?n c? selection bias. N?m expanding-window fold kh?ng ph?i n?m m?u ??c l?p. Ch?a ??nh gi? outer validation/test, ch?a refit candidate, ch?a ch?n m? h?nh cu?i, ch?a x?c minh weather forecast t?i origin; gap=0 ph? thu?c gi? ??nh label availability; schema 18 ch?a ph?i feature selection cu?i. K?t qu? Washington, D.C. 2011?2012 kh?ng ch?ng minh hi?u qu? t?i Vi?t Nam ho?c giai ?o?n 2026?2028. Provenance checksum 20 h?nh Random Forest c?n l? v?n ?? l?ch s? c?n theo d?i.

Handoff 7E.4 ch? b?o tuning reporting s?n s?ng. `academic_acceptance=false`, `final_model_selected=false`, `operational_readiness=false`. Nh?m c?n t? ki?m ch?ng ngu?n, gi?i th?ch l?a ch?n v? ho?n thi?n nh?n ??nh h?c thu?t.
SHA-256: 760/760 ???ng d?n ???c b?o v? t?n t?i; 755 checksum kh?ng ??i, 5 kh?c bi?t ??u thu?c README/t?i li?u ???c ph?p c?p nh?t, 0 thi?u v? 0 thay ??i ngo?i ph?m vi. Chi ti?t tr??c/sau t?i `outputs/verification/gradient_boosting_cv_7e3_protected_sha256_before.json` v? `..._after.json`.
