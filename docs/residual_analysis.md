# B??c 8B ? Ph?n t?ch residual v? tr??ng h?p sai s? l?n

## Ph?m vi

Ph?n t?ch h?u nghi?m s? d?ng ??ng b?n ph??ng ph?p ?? kh?a: Global Mean, Hourly Mean, Hour ? Workingday Mean v? Random Forest Reference. Ngu?n l? actual, frozen predictions v? metadata c?a canonical evaluation artifacts. T?p Test c? 3.464 gi? quan s?t t? 2012-08-08 ??n 2012-12-31; 40 gi? thi?u t? nhi?n ???c gi? thi?u, kh?ng n?i suy. M?i ph?p gh?p d?ng row identity v? timestamp.

Kh?ng n?p dataset ngu?n, kh?ng load model, kh?ng fit/predict/refit/tuning, kh?ng thay ??i Test membership hay metrics canonical. K?t qu? ch? ?? m? t? l?i sau khi kh?a m? h?nh; kh?ng d?ng ?? ch?n l?i m? h?nh.

## Quy ??c t?nh

`residual = actual - clipped_prediction`; residual d??ng l? d? ?o?n thi?u, residual ?m l? d? ?o?n th?a. Absolute error l? tr? tuy?t ??i residual; squared error l? residual b?nh ph??ng. B?o c?o MAE, RMSE, R?, Bias, MedianAE, WAPE, residual standard deviation (ddof=0), quantiles (linear interpolation), coverage t?i 25/50/100/150/200/300 l??t/gi?, Top 20 errors, concentration Top 20/1%/5%/10% theo `ceil(n*p)`, v? paired baseline comparisons. H??ng d? ?o?n v? win/tie/loss d?ng absolute tolerance 1e-10, relative tolerance 0. Top cases ???c s?p theo absolute error gi?m d?n, timestamp t?ng d?n, r?i row identity t?ng d?n.

## K?t qu? m? t? ?? ki?m ch?ng

| Ph??ng ph?p | MAE | RMSE | R? | Bias | MedianAE | WAPE |
|---|---:|---:|---:|---:|---:|---:|
| Global Mean | 174.722257 | 232.142978 | -0.110865 | 73.336958 | 141.845490 | 70.400731% |
| Hourly Mean | 113.450937 | 166.990418 | 0.425178 | 74.006973 | 69.204090 | 45.712716% |
| Hour ? Workingday Mean | 101.181910 | 144.516371 | 0.569489 | 74.132145 | 69.970109 | 40.769164% |
| Random Forest Reference | 86.259093 | 123.083460 | 0.687716 | 78.850513 | 61.495000 | 34.756323% |

C?c s? b?ng ???c l?m tr?n ?? tr?nh b?y; artifact CSV gi? ?? ch?nh x?c ??y ??. Canonical metric recomputation c? sai kh?c t?i ?a 0. Direction counts c?a Random Forest Reference l? 2.924 underpredictions, 540 overpredictions, 0 near-exact theo tolerance ?? x?c nh?n. T?t c? 3.464 c?p so s?nh ???c gh?p c?ng identity. ??y l? th?ng k? m? t?, kh?ng ph?i ki?m ??nh ? ngh?a th?ng k?.

## Artifact v? x?c minh

Artifact n?m t?i `outputs/error_analysis/residual/`, g?m b?ng extended metrics, residual/absolute-error statistics v? quantiles, coverage, concentration, clipping/direction diagnostics, Top 20 tables, paired error records v? summary, integrity checks, figure manifest, report, execution authorization/log, verification v? Step 8C handoff. Notebook: `notebooks/08_error_analysis.ipynb`; 15/15 bi?u ?? PNG 300 DPI ???c m? xem.

21 synthetic tests m?i; to?n b? 848 pytest items passed, 0 failed/skipped; 827 node ID c? ???c gi? nguy?n. `pip check` kh?ng c? dependency l?i. Research fit/predict/refit/tuning v? dataset-source parses ??u b?ng 0. SHA comparison ghi l?i inventory tr??c/sau v? ph?n lo?i ???ng d?n m?i.

## Gi?i h?n v? b??c k? ti?p

K?t qu? ph?n ?nh Capital Bikeshare t?i Washington D.C. giai ?o?n 2011?2012, ch? tr?n gi? quan s?t. Observed weather kh?ng ??i di?n weather forecast c? s?n t?i forecast origin. Bias d??ng th? hi?n residual trung b?nh d??ng theo ??nh ngh?a ?? ch?t; kh?ng t? n? m? t? to?n b? ?? l?n sai s?. C?c nh?m nh?, ph?n t?ch nh?m, feature importance v? ph?n di?n gi?i h?c thu?t thu?c c?c b??c ti?p theo v? nh?m t? ho?n thi?n. Hai gi?i h?n provenance l?ch s? t? B??c 7 v?n ???c gi?: h?n ch? SHA before-digest l?ch s? v? provenance file t?m Gradient Boosting ? tr?ng th?i PENDING kh?ng ch?n. `academic_acceptance=false`; `operational_readiness=false`. Handoff ch? m? chu?n b? B??c 8C, kh?ng c?p quy?n ch?y b??c ??.
