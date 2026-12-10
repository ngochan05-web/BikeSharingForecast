# Chuẩn bị pipeline đánh giá outer validation — Bước 7F.2

## Phạm vi

Bước này kiểm tra các factory đã khóa trong candidate registry và chạy chúng trên fixture tổng hợp nhỏ. Mã không nạp dataset Bike Sharing nghiên cứu, không đọc target outer validation/test và không cung cấp loader cho nghiên cứu. Lệnh mặc định chỉ thông báo khóa thực thi; `--run-synthetic` mới chạy kiểm tra synthetic.

## Pipeline và kiểm soát thực thi

Tám factory được kiểm tra gồm ba baseline, Linear Regression CV, Random Forest Reference/Tuned và Gradient Boosting Reference/Tuned. Module tái sử dụng API trong `src/baselines.py`, `src/linear_regression_cv.py`, `src/random_forest_cv.py` và `src/gradient_boosting_cv.py`. Mỗi factory tạo estimator mới; các ML pipeline dùng schema CV 18 đặc trưng, fit preprocessing trên phần train được truyền vào, xử lý category lạ bằng `OneHotEncoder(handle_unknown="ignore")`, và giữ chính sách dự đoán clipped là `max(0, raw)`.

Research execution có guard fail-closed: cần xác nhận handoff, policy, eligibility, evaluation plan, fingerprint, split và quyền thực thi tường minh trước khi gọi loader/evaluator. Ở 7F.2 các xác nhận chưa có, nên đường nghiên cứu bị khóa. Module không có research loader. Dữ liệu metadata split chỉ được đối chiếu từ artifact, không nạp row hay target.

## Synthetic verification

Fixture dùng 96 dòng synthetic train và 48 dòng synthetic validation, có timestamp, row identifier, nhóm category chưa thấy trong train và target synthetic. Tám phương pháp được fit/predict riêng trên fixture. Mỗi bản ghi giữ `row_identifier`, timestamp ISO, forecast origin 00:00, forecast hour index, actual và raw/clipped prediction. Checkpoint synthetic được ghi atomic, kiểm tra checksum và identity khi đọc lại; lần resume đã kiểm chứng không gọi fit/predict.

Các metric trong `outputs/model_selection/pipeline_preparation/outer_validation_synthetic_metrics.csv` chỉ minh họa kiểm tra API, không phải kết quả nghiên cứu. Không sử dụng chúng để xếp hạng hay lựa chọn mô hình. `step7f3_handoff.json` chỉ bàn giao trạng thái chuẩn bị; research authorization, outer-validation evaluation, test evaluation, final selection và academic acceptance đều false.

## Giới hạn còn lại

Policy lựa chọn, eligibility của baseline/candidate, ngân sách và kế hoạch thực thi vẫn cần nhóm xác nhận. Outer validation đã được sử dụng ở Bước 6; nó không phải holdout chưa từng xem. Weather trong dữ liệu là quan sát lịch sử, không phải weather forecast tại forecast origin. Gap 0 dựa trên giả định label availability. Schema 18 đặc trưng chưa phải feature selection cuối cùng. Kết quả synthetic không chứng minh hiệu năng mô hình nghiên cứu hoặc khả năng vận hành.

Codex hỗ trợ triển khai pipeline kiểm tra, regression tests, synthetic artifacts và tài liệu. Nhóm cần tự kiểm chứng, hiểu và giải thích mã nguồn; `academic_acceptance=false`.


## B??c 7F.3 ? ??nh gi? outer validation

Th?c nghi?m d?ng ??ng 10.437 h?ng outer-train (2011-01-01 00:00 ??n 2012-03-15 23:00) v? 3.478 h?ng outer validation (2012-03-16 00:00 ??n 2012-08-07 23:00). Loader ch? materialize 13.915 h?ng train/validation; SHA-256 c?a to?n b? t?p x? l? ???c ki?m tra tr?n bytes, kh?ng ph?n t?ch c?c gi? tr? target test. T?m c?u h?nh ?? kh?a ???c fit tr?n outer-train v? d? ?o?n m?t l?n tr?n outer validation. Kh?ng ch?y CV/tuning, kh?ng ch?n m? h?nh cu?i, kh?ng refit, kh?ng ??nh gi? test.

Ch?nh s?ch ? b??c n?y xem clipped MAE l? ti?u ch? ch?nh, clipped RMSE v? R? l? b? sung; clipping l? `max(raw_prediction, 0)`, kh?ng l?m tr?n tr??c metric. Target MAE gi?m 20% ???c t?nh t? Hourly Mean outer-validation MAE th?c t?: MAE 134.1033365415, ng??ng 107.2826692332. K?t qu? clipped (??n v? MAE/RMSE l? l??t thu? m?i gi?):

| Ph??ng ph?p | MAE | RMSE | R? | C?i thi?n MAE so v?i Hourly Mean | ??t ng??ng 20% |
|---|---:|---:|---:|---:|---|
| Global Mean | 187.746842 | 246.490539 | -0.306308 | -40.0016% | Kh?ng |
| Hourly Mean | 134.103337 | 187.727191 | 0.242296 | 0.0000% | Kh?ng |
| Hour ? Workingday Mean | 125.842642 | 169.801081 | 0.380094 | 6.1599% | Kh?ng |
| Linear Regression CV | 103.490483 | 142.394396 | 0.564056 | 22.8278% | C? |
| Random Forest Reference | 90.402837 | 123.379045 | 0.672714 | 32.5872% | C? |
| Random Forest Tuned (`rf_cv_017`) | 90.452703 | 123.224083 | 0.673535 | 32.5500% | C? |
| Gradient Boosting Reference | 97.605920 | 135.092345 | 0.607620 | 27.2159% | C? |
| Gradient Boosting Tuned (`gb_cv_023`) | 92.537857 | 125.114027 | 0.663444 | 30.9951% | C? |

??y l? so s?nh m? t? tr?n outer validation; kh?ng ch?n m? h?nh cu?i. Outer validation t?ng ???c d?ng ? B??c 6 n?n kh?ng ph?i t?p holdout ch?a t?ng quan s?t. K?t qu? retrospective d?ng observed weather, kh?ng ph?i weather forecast ?? bi?t t?i forecast origin; gi? ??nh gap=0 ph? thu?c gi? ??nh label availability ch?a ???c x?c minh v?i nh? cung c?p. Schema CV 18 ??c tr?ng ch?a ph?i feature selection h?c thu?t cu?i c?ng. K?t qu? Washington, D.C. 2011?2012 kh?ng x?c nh?n d? b?o cho Vi?t Nam ho?c c?c n?m 2026?2028.

### Th?c thi, ki?m tra v? l?ch s? retry

Attempt ??u fit/predict baseline ba l?n v? Linear Regression m?t l?n; Linear Regression g?p `KeyError: day_period` trong diagnostics sau khi d? ?o?n, tr??c khi checkpoint ???c ghi. Root cause l? diagnostics tra ??c tr?ng categorical d?n xu?t trong raw frame 11 c?t. S?a ch?a d?ng engineered validation frame. Retry Linear Regression ???c c?p ph?p ri?ng t?i y?u c?u 7F.3.1; t?ng c?ng 9 research fit v? 9 research predict cho 8 logical evaluations. Ba baseline checkpoint ???c t?i s? d?ng, kh?ng fit/predict l?i. L?ch s? failed attempt ???c gi? trong execution log.

M?t l?i ti?n ki?m kh?c do validator ch? ch?p nh?n `PASS`, trong khi h? s? 7F.1 ghi `PASS_SOURCE_CONFIG_READ` cho fingerprint Random Forest tuned l?y t? ngu?n ranking/OOF ?? nghi?m thu. Validator hi?n nh?n c? hai tr?ng th?i v? v?n ??i chi?u ?? fingerprint. B?o c?o checkpoint ph?n bi?t SHA-256 bytes c?a file v?t l? v?i digest nh?ng trong payload.

C? 8 checkpoint h?p l?, 27.824 prediction rows/identities v? 16 raw/clipped metric rows. T?t c? 16 integrity checks PASS; t?nh l?i ??c l?p metrics t? CSV prediction cho sai kh?c t?i ?a 0. Checkpoint reuse/report rebuild kh?ng ph?t sinh fit/predict. To?n b? test v? checksum ???c l?u trong `outputs/verification/`; b?o c?o m?y ??c ???c, execution log v? handoff n?m trong `outputs/model_selection/outer_validation/`. B?n giao 7F.4 ch? c?p readiness cho model-selection review; `final_model_selected=false`, `test_evaluated=false`, `operational_readiness=false`, `academic_acceptance=false`.
