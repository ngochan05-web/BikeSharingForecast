# Pipeline ti?n x? l? cho Temporal ML CV

## Ph?m vi B??c 7C.1

T?i li?u n?y m? t? Pipeline ri?ng cho Cross Validation h?i c?u theo contract 7A.1. Pipeline B??c 6 v?n d?ng schema 20 ??c tr?ng; module m?i d?ng schema CV ?? x?c nh?n g?m 11 raw input v? 7 derived feature. ??y l? schema ?ng vi?n cho CV, ch?a ph?i l?a ch?n ??c tr?ng cu?i.

## Schema v? Feature Engineering

Raw features theo th? t?: `season, mnth, hr, holiday, weekday, workingday, weathersit, temp, atemp, hum, windspeed`. C?c derived features: `hour_sin, hour_cos, month_sin, month_cos, is_weekend, day_period, hour_workingday`. Kh?ng t?nh `is_rush_hour` ho?c `is_nonworking_peak`; hai c? n?y b? t?m lo?i v? l?a ch?n c?a s? d?a tr?n target EDA to?n outer-train.

C?c ph?p bi?n ??i l?ch d?ng helper c?ng th?c B??c 5: sin/cos cho gi? v? th?ng; cu?i tu?n theo weekday 0 ho?c 6; `day_period` theo kho?ng c? ??nh night 00?05, morning 06?11, afternoon 12?17, evening 18?23; nh?n t??ng t?c c? d?ng `h08_w1`. Transformer kh?ng nh?n target ?? t?nh feature, gi? index/s? d?ng v? kh?ng s?a DataFrame ngu?n.

Feature groups ?? ki?m tra: 7 categorical (`season, mnth, hr, weekday, weathersit, day_period, hour_workingday`), 3 binary (`holiday, workingday, is_weekend`) v? 8 numerical (`temp, atemp, hum, windspeed, hour_sin, hour_cos, month_sin, month_cos`). C?c nh?m r?i nhau v? ph? ?? 18 feature. Target v? metadata kh?ng n?m trong input.

## Preprocessing theo fold

`create_cv_linear_preprocessing_pipeline()` gh?p `CVFeatureEngineer`, `ColumnTransformer`, `OneHotEncoder(handle_unknown="ignore", drop=None, sparse_output=True, dtype=float64)`, `StandardScaler(with_mean=True, with_std=True)` cho numeric, v? passthrough cho binary.

`create_cv_tree_preprocessing_pipeline()` gi? c?ng encoder/binary handling nh?ng numeric passthrough, kh?ng scaling. C? hai factory t?o object m?i ch?a fit; encoder v? scaler ch? h?c khi caller fit Pipeline tr?n fold train. Category m?i ? validation ???c encoder b? qua theo contract. Transformed dimension ???c h?c t? category quan s?t trong t?ng fold, kh?ng c? ??nh 114.

## Linear Regression CV API

- `build_linear_regression_cv_pipeline()` t?o Pipeline m?i g?m CV preprocessing v? `LinearRegression(fit_intercept=True, positive=False)`; clone ???c v? ch?a fit.
- `fit_linear_regression_cv(X_train, y_train)` ki?m tra schema/index/domain/target r?i fit Pipeline m?i tr?n d? li?u caller truy?n v?o.
- `predict_linear_regression_cv_with_diagnostics(pipeline, X)` ch? predict, kh?ng fit/refit; gi? raw/clipped prediction theo index v? diagnostics. Clipping d?ng `max(0, raw_prediction)`; kh?ng l?m tr?n.
- `evaluate_linear_regression_cv_fold(...)` t?i s? d?ng metric contract, ch? nh?n `fold_validation` ho?c fixture `synthetic_validation`; kh?ng nh?n outer validation/test. MAE l? metric ch?nh; RMSE/R? b? sung; R? kh?ng x?c ??nh gi? null v? status.

## Ki?m tra synthetic th?c t?

Hai fixture synthetic ri?ng bi?t ???c s? d?ng, kh?ng l?y h?ng t? dataset nghi?n c?u. Fixture A c? category validation ch?a th?y trong train; fixture B c? ph?n ph?i kh?c. Hi?n c? 23 check synthetic/contract PASS. Trong fixture n?y, matrix quan s?t l? csr_matrix 3?41; ??y ch? l? s? c?t c?a fixture, kh?ng ph?i k?ch th??c b?t bu?c cho fold nghi?n c?u. Scaler mean/variance ???c ??i chi?u v?i fold train; transform validation kh?ng ??i learned state. Hai fold c? scaler/encoder ??c l?p. Clone Pipeline ?? fit t?o estimator ch?a fit.

M?c tham chi?u Baseline ??c t? artifact 7B: baseline m?nh nh?t theo mean fold MAE l? `hour_workingday_mean` (48.917017; pooled OOF MAE 48.880744). Hourly Mean CV threshold gi?m 20% l? 50.454076 theo mean fold MAE v? 50.434750 theo pooled OOF. ??y l? m?c cho b??c CV m? h?nh, kh?ng ph?i k?t qu? ML ? 7C.1.

## Tr?ng th?i v? gi?i h?n

Readiness ri?ng `ready_for_retrospective_linear_cv=true` d?a tr?n contract x?c nh?n, artifact Baseline CV v? c?c check synthetic. ??y ch? l? readiness k? thu?t ?? b??c sau t? preflight v? ch?y CV h?i c?u. `ready_for_operational_forecast=false`; observed weather kh?ng ??ng ngh?a weather forecast v? th?i ?i?m c?ng b? target ch?a ???c x?c minh t? nh? cung c?p. Handoff 7B v?i `ready_for_ml_cv=false` kh?ng b? s?a. Ch?a ch?y research CV, ch?a t?nh metric ML, ch?a tuning, ch?a xem test, ch?a ch?n m? h?nh cu?i; `academic_acceptance=false`. Nh?m v?n c?n t? ki?m ch?ng, ch?nh s?a v? gi?i th?ch m?/gi? ??nh.

L?nh t?o artifact synthetic: `python -m src.linear_regression_cv --run-synthetic-checks`. L?nh m?c ??nh `python -m src.linear_regression_cv` ch? in tr?ng th?i, kh?ng n?p d? li?u hay fit. Artifact n?m trong `outputs/cross_validation/pipeline/`.

## K?t qu? ki?m tra cu?i

- 23/23 synthetic checks PASS; fixtures kh?ng l?y t? dataset nghi?n c?u.
- Diagnostics c? 4 pipeline/fixture; ??u v?o validation 3 d?ng, 11 raw c?t, 18 engineered c?t; ??u ra CSR `float64` 3?41 trong fixture c? th? n?y. Category validation ch?a g?p ???c encoder b? qua theo contract.
- To?n suite: 457 passed, 0 failed, 0 skipped; c? 34 item m?i, gi? 423 node ID c?, kh?ng m?t node ID. `pip check` s?ch; 312/312 file ???c b?o v? gi? nguy?n SHA-256.
- Kh?ng t?i ho?c fit/predict d? li?u nghi?n c?u; kh?ng ch?y ML CV, tuning hay test evaluation. Handoff cho Linear Regression CV h?i c?u ??t readiness k? thu?t ri?ng; v?n h?nh v? nghi?m thu h?c thu?t v?n ch?a ???c x?c nh?n.
