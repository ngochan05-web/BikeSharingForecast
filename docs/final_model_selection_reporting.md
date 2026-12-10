# B?o c?o k? thu?t l?a ch?n m? h?nh cu?i (B??c 7F.4)

## Ph?m vi v? ngu?n

Module `src/final_model_selection_reporting.py` ch? ??c h? s? b?n giao, registry, checkpoint v? prediction ?? l?u t?i B??c 7F.3 c?ng CV summaries ?? ???c nghi?m thu. Kh?ng ??c dataset g?c, kh?ng g?i `fit`/`predict`, kh?ng ch?y CV ho?c tuning, v? kh?ng truy c?p target test. T?m ph??ng ph?p ???c so s?nh tr?n c?ng 3.478 h?ng outer validation; 27.824 method-row identities ???c x?c minh. Metrics ???c t?nh l?i t? prediction l?u v? kh?p ngu?n v?i sai s? t?i ?a 0.

## Quy t?c ch?n

?p d?ng policy ?? x?c nh?n: outer-validation clipped MAE t?ng d?n; RMSE r?i R? ch? d?ng khi MAE b?ng nhau trong `rtol=1e-10`, `atol=1e-10`. Kh?ng d?ng CV SD, runtime, ?? ph?c t?p ho?c method ID l?m ti?u ch? ph? h?a. Kh?ng d?ng composite score.

Random Forest Reference l? winner duy nh?t theo MAE clipped = 90.4028366878. Runner-up Random Forest Tuned c? MAE 90.4527034215. Difference 0.0498667338 (0.05513% so v?i runner-up); kh?ng c? ki?m ??nh th?ng k? ho?c tuy?n b? t??ng ???ng th?c ti?n. RF Tuned c? RMSE 123.224083 v? R? 0.673535, so v?i RF Reference RMSE 123.379045 v? R? 0.672714. Policy v?n ?u ti?n MAE.

## B?ng k?t qu? outer validation

| Ph??ng ph?p | MAE clipped | RMSE clipped | R? clipped | Gi?m 20% so v?i Hourly Mean |
|---|---:|---:|---:|---|
| Global Mean | 187.746842 | 246.490539 | -0.306308 | Kh?ng |
| Hourly Mean | 134.103337 | 187.727191 | 0.242296 | Kh?ng |
| Hour ? Workingday Mean | 125.842642 | 169.801081 | 0.380094 | Kh?ng |
| Linear Regression CV | 103.490483 | 142.394396 | 0.564056 | C? |
| Random Forest Reference | 90.402837 | 123.379045 | 0.672714 | C? |
| Random Forest Tuned (rf_cv_017) | 90.452703 | 123.224083 | 0.673535 | C? |
| Gradient Boosting Reference | 97.605920 | 135.092345 | 0.607620 | C? |
| Gradient Boosting Tuned (gb_cv_023) | 92.537857 | 125.114027 | 0.663444 | C? |

Ng??ng 20% = `134.1033365415 ? 0.8 = 107.2826692332`. Gi? tr? ??y ?? v? ngu?n n?m trong CSV/JSON ??u ra; b?ng tr?n ???c l?m tr?n ?? hi?n th?.

## C?u h?nh kh?a

Random Forest Reference: `n_estimators=100`, `criterion=squared_error`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=1.0`, `bootstrap=true`, `random_state=42`, `n_jobs=2`. Fingerprint: `f3a6f7586176fdd5dc6d85d24484268e0f31c3598619c16d32760eefa90d5210`. Artifact kh?a ghi c?u h?nh, schema 18 ??c tr?ng, policy fingerprints v? checkpoint provenance; kh?ng l?u fitted model.

## Ki?m ch?ng k? thu?t v? gi?i h?n

- 8 checkpoint, 16 metric rows raw/clipped; 27.824 prediction rows.
- Timestamps, row identifiers, actual v? prediction ???c so v?i t?ng checkpoint; kh?ng gh?p ch? theo th? t? d?ng. Metric recomputation sai kh?c t?i ?a 0.
- Success threshold l?y t? Hourly Mean tr?n c?ng outer validation.
- 20 PNG 300 DPI ???c ki?m tra file v? xem tr?c quan; ?nh QA: `outputs/verification/final_model_selection_7f4_contact_sheet.png`.
- Notebook 06: 62 cells, 34 code cells th?c thi th?nh c?ng, 0 l?i; 54 cell tr??c ?? ???c gi? nguy?n ngu?n.
- Test suite: 663 passed, 0 failed, 0 skipped; 28 test items m?i, 635 node IDs c? ???c b?o to?n. `pip check` s?ch.
- Kh?ng c? fit/predict nghi?n c?u m?i; kh?ng ??nh gi? test; ch?a refit; `academic_acceptance=false`.

Outer validation ?? ???c s? d?ng ? B??c 6 n?n kh?ng ph?i holdout untouched. CV tuning ranking c? selection bias. D? li?u th?i ti?t l? observed historical weather; gap=0 d?a v?o gi? ??nh label availability; 18-feature schema ch?a ph?i quy?t ??nh feature selection h?c thu?t cu?i c?ng. K?t qu? Capital Bikeshare t?i Washington, D.C. giai ?o?n 2011?2012 kh?ng ch?ng minh hi?u n?ng v?n h?nh, hi?u n?ng t?i Vi?t Nam ho?c giai ?o?n 2026?2028. Nh?m t? ho?n thi?n nh?n ??nh h?c thu?t v? xem x?t l?a ch?n tr??c khi b??c k? ti?p ???c th?c hi?n.
