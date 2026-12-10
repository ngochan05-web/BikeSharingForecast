# Gradient Boosting Temporal CV — chuẩn bị 7E.1

## Phạm vi

Bước 7E.1 xây dựng nền tảng kỹ thuật cho Gradient Boosting CV hồi cứu. Pipeline dùng 11 raw inputs và 7 derived features theo schema CV 18 đặc trưng đã xác nhận; hai peak flags không được tạo. Pipeline tree dùng OneHotEncoder fit riêng theo fold với `handle_unknown="ignore"`, numeric/binary passthrough và không scale. Không thay factory 20 đặc trưng của Bước 6.

`src/gradient_boosting_cv.py` cung cấp factory cloneable, validate tham số, fit/predict/evaluate helpers, clipped-MAE scorer, adapter fold metadata và candidate proposal. Import hoặc lệnh mặc định không nạp dữ liệu hay fit. `--run-synthetic-checks` chỉ dùng fixtures synthetic.

## Cấu hình và proposal

Reference giữ `loss=squared_error`, `learning_rate=0.1`, `n_estimators=100`, `subsample=1.0`, `max_depth=3`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=None`, `random_state=42`, `n_iter_no_change=None`. Không truyền `criterion` vì scikit-learn 1.9.1 đánh dấu deprecated/ineffective; không có `n_jobs`, không warm start và không early stopping.

Search space gồm 1.944 cấu hình. Candidate proposal có 30 cấu hình: reference và 29 cấu hình lấy mẫu tất định từ phần còn lại, seed 42, không dùng target hay metric. Fingerprint proposal và fingerprint từng cấu hình ở `outputs/cross_validation/gradient_boosting/preparation/gradient_boosting_cv_candidate_proposal.csv` và JSON liên quan. Ranking đề xuất là mean-fold clipped MAE, population SD MAE, pooled OOF MAE, rồi candidate ID. Ranking và ngân sách tuning chưa được nhóm phê duyệt.

Ngân sách dự kiến nếu chạy riêng reference và proposal là 5 reference fits + 150 candidate-fold evaluations = 155 fit calls, chạy tuần tự. Đây là kế hoạch, chưa thực thi. Không có best candidate hoặc Gradient Boosting research metrics ở bước này.

## Timestamp và checkpoint

`src/cv_artifact_serialization.py` chỉ chấp nhận giá trị datetime cho trường thời gian; integer row ID/position không được chuyển thành timestamp. Records giữ riêng `row_identifier`, timestamp, origin 00:00 và hour index. Validator đối chiếu thứ tự và cặp row/time với membership độc lập, đồng thời kiểm tra fold bounds. Checkpoint JSON có provenance fingerprints, embedded SHA-256 và atomic create không overwrite.

## Kiểm tra synthetic và giới hạn

Hai synthetic fixtures tạo 2 fit và 2 predict, hỗ trợ category chưa gặp, CSR float64, stage cuối khớp prediction đầy đủ, và kiểm tra checkpoint round-trip. Dữ liệu nghiên cứu không được nạp để fit/predict. CV hồi cứu dùng observed weather; đây không phải forecast weather tại origin. Gap 0 dựa trên giả định label availability của nhóm. Schema 18 chưa phải feature selection cuối cùng. Handoff cho phép chuẩn bị, không cấp phép thực thi nghiên cứu hoặc tuning; `academic_acceptance=false`.

7D.5 snapshot 7D.4 không chứa đường dẫn của 20 PNG Random Forest nên không có checksum cũ để so sánh. Hash hiện tại khớp snapshot trước/sau và manifest 7D.5; thời điểm sinh hình trước baseline 7D.5 chưa có provenance đầy đủ. Không sửa hình hay snapshot lịch sử.

## Kiểm tra kỹ thuật 7E.1

Lệnh mặc định `python -m src.gradient_boosting_cv` chỉ in trạng thái. Lệnh `python -m src.gradient_boosting_cv --run-synthetic-checks` chạy 2 fit và 2 predict synthetic, không có research fit/predict. Hai fold synthetic tạo lần lượt 44 và 47 transformed columns dưới dạng CSR `float64`; đây là fixture dimension, không phải số cột dự kiến của fold nghiên cứu. Checkpoint round-trip được ghi/đọc trong thư mục tạm, kiểm tra SHA và row/time order.

Toàn suite: 553 passed, 0 failed, 0 skipped; 21 pytest node ID mới, giữ đủ 532 node ID cũ. `pip check` không báo dependency lỗi. Trong 684 đường dẫn bảo vệ, 680 không đổi và 4 thay đổi tài liệu được phép; không có file thiếu hoặc thay đổi ngoài phạm vi. Chi tiết snapshot tại `outputs/verification/gradient_boosting_cv_7e1_test_inventory.json` và hai file `gradient_boosting_cv_7e1_protected_sha256_*.json`.

Preparation artifacts: 5 CSV và 6 JSON; 30 candidate duy nhất, gồm reference, được sinh từ search space 1.944 tổ hợp. Handoff báo `ready_for_retrospective_gradient_boosting_reference_cv=true` nhưng `research_execution_authorized=false`; tuning proposal chưa được phê duyệt và `academic_acceptance=false`.

## B??c 7E.2 ? Reference Temporal CV

L?nh t??ng minh `python -m src.gradient_boosting_cv_experiment --run-cv` ?? ch?y c?u h?nh Reference m?t l?n tr?n 5 fold membership ?? x?c nh?n. M?i fold d?ng GradientBoostingRegressor v?i `loss=squared_error`, `learning_rate=0.1`, `n_estimators=100`, `subsample=1.0`, `max_depth=3`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=None`, `random_state=42`, `n_iter_no_change=None`; criterion kh?ng truy?n theo API 6D, kh?ng c? `n_jobs`, early stopping ho?c warm start. C?u h?nh c? ??nh ???c ?p d?ng qua factory CV, c?n helper ch? cho ph?p tham s? trong search dimensions khi tuning.

C? 5 fit v? 5 predict th?nh c?ng; t?ng fit time ?o ???c kho?ng 3.005 gi?y, t?ng predict time kho?ng 0.094 gi?y. N?m fold c? 5.251 OOF rows. Clipped metrics: mean-fold MAE 50.175686, population SD MAE 11.600467, mean-fold RMSE 72.367686, mean-fold R? 0.695985; pooled OOF MAE/RMSE/R? l?n l??t 50.189490/74.119654/0.713501. Raw mean-fold MAE 50.497210; c? prediction ?m ? folds 2?5, t?ng clipping changes l? 276; kh?ng l?m tr?n tr??c metric. M?c ti?u gi?m MAE 20% so v?i Hourly Mean ??t cho mean-fold (ng??ng 50.454076) v? pooled OOF (ng??ng 50.434750). So v?i Hour ? Workingday Mean, clipped MAE Gradient Boosting cao h?n kho?ng 2.57% theo mean-fold v? 2.68% theo pooled. K?t qu? kh?ng tuy?n b? th?ng m?i metric ho?c l? m? h?nh cu?i.

Artifact ? `outputs/cross_validation/gradient_boosting/reference/`: 17 CSV v? fold/summary metrics, OOF, diagnostics, preprocessing/unknown categories, feature names/importance, tree stages/loss, runtime, comparisons, targets v? integrity checks; 3 h? s? JSON ch?nh (execution log, training report, handoff), 1 JSON ghi failed attempt ti?n-fit v? 5 checkpoint JSON. C?c ch?n nghi?m ??c l?p x?c nh?n row/time alignment v?i membership v? actual, metrics t?nh l?i kh?p, 560 transformed importance rows, 90 grouped importance rows, 500 tree rows v? 500 internal training-loss rows. Ma tr?n preprocessing l? CSR float64, dimension theo fold thay ??i nh? tr?n.

M?t helper invocation ban ??u b? t? ch?i do truy?n c? fixed parameters v?o validator; l?i x?y ra tr??c estimator fit (0 fit/0 predict) v? ???c l?u ri?ng. L??t ch?y th?nh c?ng t?o ??y ?? artifact nh?ng process tr? m? l?i ? c?u in t?ng k?t sau ghi file do t?n counter c?; ?? s?a th?ng b?o. Ba b?ng comparison sau ?? ???c t?i t?ng h?p t? OOF ?? l?u ?? c? c? mean-fold v? pooled rows; kh?ng ph?t sinh fit/predict b? sung. Full suite: 560 passed, 0 failed/skipped; 553 node ID c? gi? nguy?n, th?m 7; `pip check` s?ch. Protected SHA inventory tr??c/sau c? 704 ???ng d?n: 699 kh?ng ??i, 5 t?i li?u trong ph?m vi ???c ph?p c?p nh?t, 0 thi?u/ngo?i ph?m vi; chi ti?t ? `outputs/verification/gradient_boosting_cv_7e2_protected_sha256_*.json`.

Gi?i h?n: ??y l? retrospective CV tr?n Washington, D.C. 2011?2012; weather l? quan s?t l?ch s?, kh?ng ph?i forecast weather; gap=0 ph? thu?c gi? ??nh label availability; schema 18 ch?a ph?i l?a ch?n cu?i; kh?ng ??nh gi? outer validation/test, kh?ng tuning, kh?ng ch?n/refit m? h?nh cu?i v? ch?a c? operational ho?c academic acceptance. Handoff 7E.3 ch? s?n s?ng cho b??c chu?n b? tuning; tuning execution v?n false.

### Tuning ti?p theo ? B??c 7E.3

B??c 7E.3 ??nh gi? proposal 30 candidate tr?n 5 fold; 5 Reference checkpoint ???c x?c minh v? t?i s? d?ng, 145 fit/predict m?i. K?t qu? v? gi?i h?n ???c ghi t?i [docs/gradient_boosting_tuning.md](gradient_boosting_tuning.md); artifact n?m d??i `outputs/cross_validation/gradient_boosting/tuning/`. Candidate ??u b?ng l? best searched candidate trong CV n?y, kh?ng ph?i m? h?nh cu?i. Kh?ng d?ng outer validation/test, kh?ng refit v? `academic_acceptance=false`.
Protected SHA-256 7E.3: 760/760 ???ng d?n; 755 checksum kh?ng ??i v? 5 thay ??i l? c?c t?i li?u trong ph?m vi.


## B??c 7E.4 ? B?o c?o Gradient Boosting CV

B?o c?o ???c t?ng h?p t? OOF, checkpoint v? c?c h? s? ?? l?u ? 7E.2?7E.3; b??c n?y kh?ng fit ho?c predict l?i m? h?nh. K?t qu? c? 30 candidate, 157.530 OOF rows, 18 b?ng CSV ph?n t?ch, 2 CSV manifest v? 18 bi?u ?? PNG 300 DPI. `gb_cv_023` ??ng ??u theo mean-fold clipped MAE 47,476564 rides/hour; kho?ng c?ch t?i candidate th? hai l? 0,059758. ??y l? best searched candidate tr?n c?ng n?m fold, kh?ng ph?i m? h?nh cu?i. T?m ph??ng ph?p ???c ??i chi?u tr?n 5.251 quan s?t OOF.

Notebook 06 c? 54 cell (28 code cells), ch?y th?nh c?ng 28/28 b?ng project `.venv`; 48 cell ngu?n tr??c ?? ???c gi? nguy?n. Full suite: 571 passed, 0 failed, 0 skipped; 5 node ID m?i v? to?n b? 566 node ID c? ???c gi?. `pip check` s?ch. Chi ti?t ? `outputs/cross_validation/gradient_boosting/reporting/` v? snapshot trong `outputs/verification/gradient_boosting_cv_7e4_*`. Kh?ng d?ng outer validation/test; `academic_acceptance=false`.
