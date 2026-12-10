# B?o c?o Gradient Boosting Temporal CV

## Ph?m vi

B??c 7E.4 t?ng h?p c?c artifact ?? l?u ? 7E.2?7E.3. Module `src/gradient_boosting_cv_reporting.py` kh?ng fit, predict, tuning hay ??c outer validation/test; entrypoint t??ng minh l?:

```powershell
.\.venv\Scripts\python.exe -m src.gradient_boosting_cv_reporting --build-report
```

## B?o c?o v? k?t qu?

??u ra n?m t?i `outputs/cross_validation/gradient_boosting/reporting/`: 18 CSV v? 18 PNG 300 DPI c?ng b?o c?o JSON v? handoff. C?c b?ng g?m candidate/ranking, so s?nh t?m ph??ng ph?p, metrics theo fold, ?? ?n ??nh, ti?u ch? m?c ti?u, residual, l?i theo gi?, paired error theo row identity, l?i l?n, runtime, complexity, importance Reference, execution audit, observation register, figure manifest v? artifact manifest. B?o c?o x?c minh 30 candidate, 150 logical candidate-fold evaluations, 145 checkpoint files c?ng 5 Reference reuse records v? 157.530 OOF rows. Vi?c d?ng reporting th?c hi?n 0 fit v? 0 predict.

`gb_cv_023` c? mean-fold clipped MAE 47,476564 rides/hour, pooled OOF MAE 47,494672; c?ch candidate th? hai 0,059758. Ranking d?ng c?ng n?m folds ?? t?m ki?m n?n c? selection bias; kh?ng c? ki?m ??nh ? ngh?a th?ng k? v? kh?ng ch?n m? h?nh cu?i. Comparison g?m Global Mean, Hourly Mean, Hour ? Workingday Mean, Linear Regression, RF Reference/Tuned v? GB Reference/Tuned.

T?m ph??ng ph?p c?ng c? 5.251 OOF rows. Mean-fold MAE th?p nh?t thu?c RF Tuned (47,440637), k? ??n GB Tuned (47,476564). Theo pooled RMSE/R?, GB Tuned l? 72,670214/0,724597; Hour ? Workingday Mean ??t 73,593021/0,717559. Kh?ng m?t metric ??n l? ch?ng minh ?u th? to?n di?n. Tuned feature importance kh?ng ???c l?u; bi?u ?? importance ch? d?ng artifact Reference.

## Bi?u ?? v? Notebook

18 h?nh g?m ranking, so s?nh ph??ng ph?p, fold MAE, stability, success criteria, m? t? hyperparameter, residual distribution/scatter, hourly MAE, clipping, runtime, complexity, Reference feature importance, actual-predicted, OOF timeline, mean-vs-pooled, paired error v? fold relative change. Manifest l?u SHA-256, k?ch th??c, DPI v? tr?ng th?i QA. T?t c? 18 h?nh ???c xem qua contact sheet; ch?n h?nh ???c m? ri?ng.

Notebook 06 ???c n?i th?m ph?n 7E.4 theo h??ng ??c artifact; 48 cell c? gi? nguy?n. Notebook c? 54 cell, g?m 28 code cell; 28/28 ch?y b?ng `.venv`, kh?ng c? error output. Notebook kh?ng ch?y fit/predict.

## Gi?i h?n

??y l? retrospective CV tr?n outer-train Washington, D.C. 2011?2012. Weather quan s?t l?ch s? kh?ng ph?i weather forecast c? s?n t?i forecast origin; gap=0 d?a tr?n gi? ??nh label availability c?a nh?m. Schema 18 ??c tr?ng ch?a ph?i feature selection cu?i c?ng. Vi?c ch?n candidate v? ??nh gi? tr?n c?ng folds t?o selection bias; n?m fold kh?ng ph?i c?c m?u suy lu?n ??c l?p. Ch?a c? ??nh gi? ??c l?p outer validation/test, refit, l?a ch?n cu?i, operational readiness ho?c academic acceptance. K?t qu? kh?ng ch?ng minh kh? n?ng d? b?o t?i Vi?t Nam hay giai ?o?n 2026?2028. Nh?m c?n t? di?n gi?i b?ng ch?ng v? ho?n thi?n nh?n ??nh h?c thu?t.

## Ki?m tra k? thu?t

Full pytest: 571 passed, 0 failed, 0 skipped. So v?i snapshot tr??c b??c c? 566 node ID, th?m 5 v? kh?ng m?t node ID c?. `pip check` kh?ng c? dependency l?i. B?o c?o JSON strict; `academic_acceptance=false`, `final_model_selected=false`, `outer_validation_evaluated=false`, `test_evaluated=false`.

## Ghi chú nghiệm thu 7E.5
Acceptance độc lập xác nhận 150 candidate-fold logical evaluations và 300 dòng raw/clipped fold metrics. Báo cáo nguồn 7E.4 hiện ghi nhầm trường `source_artifact_verification.logical_evaluations=300`; artifact nguồn được giữ nguyên, mục này là blocker kỹ thuật. Xem `docs/gradient_boosting_cv_acceptance.md` và acceptance artifacts.


## Hi?u ch?nh 7E.5.1 ? b? ??m evaluation v? metric rows

B?n report 7E.4 ban ??u g?n `len(fold)` v?o `source_artifact_verification.logical_evaluations`. V? fold-metrics CSV c? m?t h?ng `raw` v? m?t h?ng `clipped` cho m?i c?p, s? 300 l? metric rows; s? evaluation candidate-fold l? 150. B?n v? x?c th?c danh s?ch candidate theo proposal, fold theo `temporal_cv_fold_summary.csv`, uniqueness v? ?? hai variants, r?i ??i chi?u ?? 150 c?p v?i `completed_evaluations` trong tuning execution log. C?c gi? tr? report hi?n t?ch: logical evaluations=150; raw rows=150; clipped rows=150; total metric rows=300; successful research fits/predicts trong l?ch s?=145; Reference checkpoint reuse=5; checkpoint resume reuse=145.

Ch?y ch? hi?u ch?nh metadata b?ng `python -m src.gradient_boosting_cv_reporting --refresh-metadata`; l?nh kh?ng d?ng b?ng/h?nh, kh?ng g?i fit/predict v? kh?ng ch?y tuning. B?o c?o, audit CSV, reporting checks, artifact manifest v? handoff ???c l?m m?i; 18 PNG kh?ng ??i. Correction root cause, affected artifact list, backup checksums v? file investigation ? `outputs/cross_validation/gradient_boosting/corrections/7e5_1/`.
