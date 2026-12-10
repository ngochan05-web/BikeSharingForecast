# BikeSharingForecast

Đồ án cuối kỳ học phần **Lập trình cho Trí tuệ nhân tạo và Khoa học dữ liệu** (mã học phần 04224), Trường Đại học Hùng Vương TP. Hồ Chí Minh.

## Đề tài

**Đề tài 8: Dự đoán nhu cầu thuê xe đạp công cộng (UCI Bike Sharing).**

Bài toán chính dự kiến là dự đoán tổng số lượt thuê xe trong từng giờ tại Washington D.C. bằng dữ liệu UCI Bike Sharing. Biến mục tiêu là `cnt`; dữ liệu ưu tiên là `hour.csv`.

## Phạm vi nghiên cứu

- Phạm vi chính: Washington D.C., Hoa Kỳ.
- Dữ liệu lịch sử dự kiến: UCI Bike Sharing 2011–2012.
- Phạm vi mở rộng: đánh giá điều kiện áp dụng tại TP. Hồ Chí Minh.
- Giai đoạn 2026–2028 chỉ được trình bày đúng bản chất là kiểm thử hồi cứu hoặc dự báo theo kịch bản nếu chưa có dữ liệu vận hành và dữ liệu ngoại sinh tương ứng; không tuyên bố là dự báo thực tế chính xác.

Nguồn dữ liệu dự kiến: [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset).

## Trạng thái hiện tại

Bước 1–6 có sản phẩm/thí nghiệm kỹ thuật; nghiệm thu học thuật do nhóm thực hiện. Bước 6D.4 giữ trạng thái PENDING theo hồ sơ hiện có. Bước 7A.1 đã ghi nhận schema CV 18 đặc trưng, gap=0 theo giả định nhãn khả dụng và origin 00:00 mỗi ngày. Sẵn sàng kỹ thuật cho Baseline CV hồi cứu trên outer-train; chưa chạy CV. CV mô hình vận hành còn chờ xác minh weather forecast/scenario. Toàn suite sau 7A.1 có 402 pytest items passed; chưa đánh giá test.

Tài liệu chính: [`docs/problem_definition.md`](docs/problem_definition.md).

Chạy chương trình chia tập và toàn bộ kiểm thử trong môi trường .venv:

```powershell
.\.venv\Scripts\python.exe -m src.data_splitting
.\.venv\Scripts\python.exe -m src.feature_engineering
.\.venv\Scripts\python.exe -m src.preprocessing
.\.venv\Scripts\python.exe -m src.preprocessing_pipeline
.\.venv\Scripts\python.exe -m src.preparation_reporting
.\.venv\Scripts\python.exe -m pytest -v --basetemp=.pytest_tmp_codex -p no:cacheprovider
```

Khi đọc dữ liệu processed, dùng parse_dates cho dteday và timestamp. X/y và các đặc trưng dẫn xuất của ba tập chỉ được tạo trong bộ nhớ; báo cáo schema/chia tập và Feature Engineering được lưu trong `outputs/preprocessing/`. Các đặc trưng giờ cao điểm là ứng viên theo EDA train, chưa phải quyết định tối ưu hay đã được nhóm nghiệm thu.

## Quy trình 10 bước

1. Xác định bài toán.
2. Thu thập và tìm hiểu dữ liệu.
3. Làm sạch dữ liệu.
4. Khám phá và trực quan hóa dữ liệu (EDA).
5. Chuẩn bị đặc trưng.
6. Huấn luyện mô hình.
7. Đánh giá mô hình.
8. Phân tích lỗi và giới hạn.
9. Triển khai demo.
10. Viết báo cáo, chuẩn bị trình bày, demo và vấn đáp.

## Cấu trúc định hướng

```text
BikeSharingForecast/
├── data/
│   ├── raw/                 # Dữ liệu gốc, không chỉnh sửa
│   ├── interim/             # Đề xuất cho dữ liệu trung gian ở bước sau
│   └── processed/           # Đề xuất cho dữ liệu đã xử lý ở bước sau
├── docs/                    # Tài liệu nghiên cứu và nhật ký
├── notebooks/               # Đề xuất cho notebook EDA/thử nghiệm
├── reports/                 # Đề xuất cho hình, bảng và báo cáo
├── src/                     # Đề xuất cho mã nguồn tái sử dụng
├── tests/                   # Đề xuất cho kiểm thử
├── .venv/                   # Môi trường ảo cục bộ, không đưa lên Git
├── AGENTS.md
├── README.md
└── requirements.txt
```

Ở Bước 1 chỉ tạo tài liệu cần thiết; các thư mục đề xuất còn lại sẽ được tạo khi bước tương ứng bắt đầu.

## Nguyên tắc học thuật

- Không bịa dữ liệu, kết quả thực nghiệm hoặc tài liệu tham khảo.
- Phân biệt rõ kết quả quan sát, giả thuyết và quyết định thiết kế.
- AI chỉ hỗ trợ giải thích, tạo khung, rà soát và sửa lỗi; nhóm chịu trách nhiệm kiểm chứng, viết lại theo hiểu biết và bảo vệ mọi quyết định.
- Ghi lại việc sử dụng AI trong `docs/AI_USAGE.md`.

## Bước 6A — Baseline

Chạy ba baseline, chỉ fit trên train và xem kết quả train/validation:

```powershell
.\.venv\Scripts\python.exe -m src.baselines
```

Đầu ra được ghi trong outputs/baselines/. Không đánh giá test trong Phần A. Xem docs/baselines.md để biết phương pháp và giới hạn.

## Bước 6B.2.4 — Linear Regression ban đầu

Lần chạy kỹ thuật ban đầu fit trên train và đánh giá train/validation; dùng clipped prediction làm kết quả chính theo quyết định của nhóm. Validation clipped MAE là 103.490650, thấp hơn Hourly Mean 22.827684% trên cùng split. Chưa đánh giá test, chưa chạy các mô hình còn lại hoặc hoàn tất Bước 6; nhóm vẫn cần rà soát, giải thích và nghiệm thu kết quả. Xem báo cáo huấn luyện tại outputs/models/linear_regression/linear_regression_training_report.json.

Hướng dẫn gốc của giảng viên đã được trích xuất theo trang tại [`document/Huong_Dan_Do_An_CuoiKy.md`](document/Huong_Dan_Do_An_CuoiKy.md). Đối chiếu tiến độ và phần còn thiếu được ghi ở cuối `docs/project_progress.md`.

## Bước 6B.3 — Báo cáo Linear Regression

Bước 6B.3 đã tạo bảng hệ số, sáu biểu đồ và báo cáo nhận định có chỗ để nhóm tự viết từ artifact train/validation của Bước 6B.2.4. Hệ số được trích bằng một lần fit lại chỉ trên train và được đối chiếu với artifact gốc. Tập test vẫn chưa được sử dụng; nghiệm thu học thuật và nhận định vẫn do nhóm thực hiện. Chi tiết nằm trong [`docs/linear_regression.md`](docs/linear_regression.md), báo cáo máy đọc tại `outputs/models/linear_regression/linear_regression_report.json`.


## Bước 6B.4 — Nghiệm thu kỹ thuật Linear Regression

Hồ sơ nghiệm thu đã kiểm tra 14 artifact có sẵn mà không huấn luyện lại: manifest tại outputs/models/linear_regression/linear_regression_artifact_manifest.csv, bảng 22 kiểm tra tại linear_regression_acceptance_checks.csv, handoff tại linear_regression_handoff.json và báo cáo cuối tại linear_regression_final_report.json. Kết quả: 19 PASS, 0 FAIL, 3 PENDING. Toàn suite đạt 274 test; pip check sạch; 93/93 checksum của 79 file trước đó và 14 artifact Linear Regression khớp. Không dùng tập test để fit, predict hoặc tính metric. Xem docs/project_progress.md và docs/linear_regression.md để biết việc nhóm còn cần hoàn thiện.
## Bước 6C.1 — Random Forest (kiểm thử kỹ thuật)

Module `src/random_forest_model.py` và kiểm thử synthetic nằm trong `tests/test_random_forest_model.py`. Trạng thái ở bước này chỉ là kiểm thử kỹ thuật bằng fixture nhỏ; chưa fit dữ liệu nghiên cứu, chưa tạo metric thực nghiệm, chưa đánh giá test, chưa tuning và chưa cross-validation. Xem [`docs/random_forest.md`](docs/random_forest.md). Quyết định cuối cùng về schema và nghiệm thu học thuật vẫn thuộc về nhóm.


## Bước 6C.2 — Thí nghiệm Random Forest ban đầu

Đã chạy một cấu hình Random Forest 100 cây, fit trên train và đánh giá train/validation theo ranh giới thời gian. Validation clipped MAE là 90,098895, thấp hơn Hourly Mean 32,813831% trong lần thử nghiệm. Đây là kết quả ban đầu trên schema 20 đặc trưng nhóm xác nhận để so sánh; chưa CV/tuning, chưa đánh giá test, chưa chọn mô hình cuối và chưa nghiệm thu học thuật. Chi tiết artifact xem tại `outputs/models/random_forest/` và [`docs/random_forest.md`](docs/random_forest.md).

## Bước 6C.3 — Báo cáo Random Forest

Đã bổ sung báo cáo feature importance, importance tổng hợp theo 20 đặc trưng ứng viên, thống kê cây, so sánh khoảng cách train-validation, 10 biểu đồ và phần Random Forest trong notebook 05. Để trích thuộc tính cây, Pipeline được tái dựng một lần chỉ trên train; dự đoán/metrics tái dựng đã đối chiếu với artifact 6C.2, còn bảy artifact huấn luyện gốc được bảo toàn. Không đánh giá test hoặc chọn mô hình cuối. Nhóm vẫn cần tự viết nhận định, rà soát các quyết định đặc trưng và nghiệm thu học thuật.


Kiểm tra kết thúc: toàn suite thực tế đạt 297/297; reporting module đạt 7/7; `pip check` báo không có dependency lỗi. Notebook 05 có 31 cell, gồm 12/12 code cell đã thực thi và không có error output. Cả 10 PNG được xem trực quan qua bảng tổng quan; 108/108 checksum được bảo vệ khớp.

## Bước 6C.4 — Nghiệm thu kỹ thuật và bàn giao Random Forest (2026-12-06)

Audit 23 artifact đã có (11 CSV, 2 JSON, 10 PNG) mà không huấn luyện lại; tạo manifest, 26 dòng acceptance checks, test inventory, handoff JSON và final report JSON. Kiểm tra metric/prediction, so sánh Baseline/LR, 116 importance, mapping 20 đặc trưng, 100 cây, temporal boundaries, feature register, notebook và mã nguồn. Tất cả 23 artifact đầu vào đọc được, đủ schema/kích thước; validation metric được tính lại từ 3.478 prediction; không tìm thấy kết quả test.

Snapshot đầu/cuối của 129 file (101 file theo các nhóm bảo vệ đã ghi nhận, 23 artifact RF và 5 file mã/test/notebook RF) khớp SHA-256. Acceptance checks: 22 PASS, 0 FAIL, 4 PENDING. Ba mục PENDING thuộc diễn giải/feature decisions/nghiệm thu của nhóm; mục còn lại là đối chiếu lịch sử test. Academic acceptance vẫn false; handoff readiness đang PENDING cho đến khi có thể xác minh test history cũ.

Đối chiếu test: trước khi thêm test C6.4, `pytest --collect-only -q` thu được 297 mục (mốc C6.2 được báo cáo là 296); hai module RF có 16 model tests + 7 reporting tests = 23 (mốc cũ được báo cáo là 22). C6.4 thêm 4 test item, tổng suite hiện tại 301. C6.3 từng ghi “6 test mới”, nhưng không có Git repository hoặc snapshot/log collection cũ đọc được; thư mục pytest tạm của người dùng bị từ chối truy cập và không được kiểm tra để đối chiếu danh sách; mức tăng tổng thể trước C6.4 chỉ là một item. Không có bằng chứng test cũ bị xóa/làm yếu, nhưng thiếu snapshot nên không thể loại trừ tuyệt đối.

Chạy cuối: toàn suite 301 passed, 0 failed, 0 skipped; 4 acceptance tests mới passed; `pip check` sạch. Không fit lại, không đánh giá test, không CV/tuning. Ba mục PENDING học thuật và tình trạng nghiệm thu kỹ thuật có giải thích trong `random_forest_final_report.json`.

## Bước 6D.1 — Gradient Boosting (kiểm thử synthetic)

`src/gradient_boosting_model.py` có Pipeline factory, validation, fit, predict diagnostics và evaluate; chỉ kiểm tra bằng synthetic, chưa nạp hay fit dữ liệu nghiên cứu. Tree preprocessing sparse CSR được dùng trực tiếp. Với scikit-learn 1.9.1, `criterion` đã deprecated và không còn tác dụng nên factory bỏ đối số đó để dùng mặc định mà không phát FutureWarning. Random Forest handoff cùng các mục PENDING không bị thay đổi. Xem [`docs/gradient_boosting.md`](docs/gradient_boosting.md).

## Bước 6D.2 — Gradient Boosting ban đầu

Đã chạy tường minh bằng `python -m src.gradient_boosting_model --run-experiment`: Pipeline fit một lần trên 10.437 dòng train, đánh giá train và 3.478 dòng validation; không đánh giá test. Validation clipped MAE là 96,251529, cải thiện 28,225850% so với Hourly Mean trong lần chạy này. Đây là thí nghiệm cấu hình ban đầu, chưa chọn mô hình cuối, chưa CV/tuning và chưa nghiệm thu học thuật. Artifact nằm tại `outputs/models/gradient_boosting/`; chi tiết và giới hạn ở [`docs/gradient_boosting.md`](docs/gradient_boosting.md).



## Bước 6D.3 — Báo cáo Gradient Boosting

Đã tạo bảng importance (116 transformed/20 grouped), tree statistics, training loss, staged metrics, 11 PNG, 16 câu hỏi cho nhóm và report JSON. Notebook 05 đọc artifact, 15/15 code cell đã chạy. Reporting tái dựng train-only ba lần: hai lượt dừng sau fit do lỗi tích hợp; lượt thứ ba hoàn tất, validation prediction khớp artifact gốc (max absolute difference 0). Tám artifact huấn luyện gốc không đổi.

## Bước 6D.4 — Nghiệm thu kỹ thuật và bàn giao Gradient Boosting

Acceptance chỉ đọc 27 artifact (14 CSV, 2 JSON, 11 PNG), không fit/predict. Có 27 tiêu chí: 24 PASS, 0 FAIL, 3 PENDING. Staged metrics là dạng wide: 100 stage × 2 split, mỗi dòng có raw và clipped metrics; stage 100 khớp artifact. Validation metrics tính lại từ 3.478 prediction, khớp trong tolerance 1e-10. SHA-256 của 171 file duy nhất khớp; 346 node ID cũ được giữ, thêm 5 test, tổng 351 passed; pip check sạch.

QA metadata ảnh đạt; QA trực quan PENDING vì hệ điều hành từ chối quyền đọc ảnh. Academic acceptance=false; 16 nhận định sinh viên và quyết định cuối cho 20 đặc trưng thuộc nhóm. Random Forest handoff vẫn PENDING. Không đánh giá test, tuning/CV/feature selection hoặc xuất model.


### Bước 6E — So sánh phương pháp ban đầu

Báo cáo so sánh artifact Baseline và ba mô hình ML đã lưu được tạo bằng lệnh tường minh `python -m src.model_comparison --run-comparison`. Tác vụ chỉ đọc artifact, không fit/predict lại và không đánh giá test. Kết quả là mô tả ban đầu, chưa chọn mô hình cuối cùng; xem [`docs/model_comparison.md`](docs/model_comparison.md).


## Bước 7A — Thiết kế Temporal Cross Validation

Đã tạo audit 20 đặc trưng, schema CV 18 đặc trưng (tạm loại hai cờ peak có ngưỡng được chọn từ EDA target toàn outer-train), và 5 expanding-window folds chỉ dùng timestamp outer-train. Bước 7A.1 ghi nhận nhóm xác nhận schema cho CV, gap=0 theo giả định nhãn giờ đã hoàn tất có sẵn, cùng một origin 00:00 mỗi ngày tạo 24 dự đoán. Readiness chỉ áp dụng cho Baseline CV hồi cứu trên outer-train; không phải xác nhận chất lượng dự báo vận hành. Chưa chạy CV hoặc tuning, không fit/predict mô hình, không dùng target test. Xem [`docs/temporal_cross_validation.md`](docs/temporal_cross_validation.md).

## B??c 7B ? Temporal CV cho ba Baseline (2026-12-07)

?? ho?n th?nh CV h?i c?u cho Global Mean, Hourly Mean v? Hour ? Workingday tr?n n?m fold c?a outer-train. K?t qu?, OOF predictions, profile theo fold, fallback, integrity checks, b?o c?o v? t?m h?nh n?m trong `outputs/cross_validation/baselines/`. Mean fold MAE ???c ?u ti?n; pooled OOF metrics ???c b?o ri?ng. L?n ch?y ho?n ch?nh c? 15 fit (m?i baseline trong m?i fold); nh?t k? c?ng ghi m?t l?n d?ng tr??c fit v? m?t l?n l?i t?ch h?p sau 15 fit. Kh?ng d?ng outer validation/test target, kh?ng ch?y ML CV/tuning v? ch?a ch?n m? h?nh cu?i. Xem [`docs/baseline_cv.md`](docs/baseline_cv.md). Notebook 06 ??c c?c artifact, kh?ng fit l?i. Academic acceptance=false v? ready_for_ml_cv=false.

### Ki?m tra ho?n t?t (2026-12-07)

To?n b? suite: 423 passed, 0 failed, 0 skipped; 21 pytest item m?i, gi? nguy?n 402 node ID tr??c b??c v? kh?ng c? node ID b? m?t. `pip check` s?ch. Notebook 06 ch?y 10/10 code cell tr?n `.venv`, kh?ng error; 12 source cell c? ???c b?o to?n. T?m PNG ???c xem tr?n contact sheet ?? r? b? c?c. SHA-256: 229/229 file b?o v? kh?p. Nh?t k? fit c? 3 attempt v? 30 fit calls t?ch l?y, trong ?? l?n ch?y th?nh c?ng c? 15.

## B??c 7C.1 ? Pipeline Temporal CV 18 ??c tr?ng (2026-12-07)

?? th?m `src/cv_feature_engineering.py`, `src/cv_preprocessing_pipeline.py` v? `src/linear_regression_cv.py`. ??y l? pipeline CV ri?ng; schema B??c 6 v? factory 20 ??c tr?ng kh?ng b? thay ??i. Transformer t?o 11 raw + 7 derived features, b? hai peak flags, encoder/scaler ???c fit theo d? li?u train m? caller truy?n v?o. Synthetic validation ??t 23/23 check; chi ti?t v? gi?i h?n xem [`docs/cv_preprocessing_pipeline.md`](docs/cv_preprocessing_pipeline.md). B??c n?y kh?ng n?p dataset nghi?n c?u, kh?ng ch?y CV nghi?n c?u, kh?ng ??nh gi? test ho?c tuning. Handoff 7B `ready_for_ml_cv=false` ???c gi? nguy?n; readiness h?i c?u ri?ng c? trong `outputs/cross_validation/pipeline/step7c2_handoff.json`, nghi?m thu h?c thu?t v?n false.

#### Ki?m tra cu?i B??c 7C.1 (2026-12-07)

C?c pipeline CV 18 ??c tr?ng ?? qua 23/23 synthetic checks. To?n suite ??t 457 passed, 0 failed, 0 skipped; th?m 34 pytest item v? gi? nguy?n 423/423 node ID c?. `pip check` kh?ng c? l?i; SHA-256 kh?p 312/312 file ???c b?o v?. Ch? d?ng fixture synthetic, kh?ng n?p hay fit/predict d? li?u nghi?n c?u. Readiness k? thu?t cho Linear Regression CV h?i c?u ? handoff ri?ng l? true; readiness v?n h?nh false, `ready_for_ml_cv` c?a h? s? 7B v?n false, academic acceptance false.

## B??c 7C.2 ? Temporal CV cho Linear Regression (2026-12-07)

?? ch?y retrospective CV tr?n n?m fold outer-train ?? x?c nh?n: m?i fold c? pipeline ri?ng, fit duy nh?t tr?n fold train; 5 fit th?nh c?ng, 5 validation prediction, 5.251 OOF rows. Clipped mean-fold MAE 53.520949 (SD 10.925865), pooled OOF MAE 53.515299. K?t qu? c?i thi?n 15.137164% so v?i Hourly Mean theo mean fold v? 15.113610% theo pooled OOF, ch?a ??t m?c ti?u 20%; MAE v?n cao h?n Hour ? Workingday Mean. Kh?ng d?ng outer validation/test, kh?ng tuning hay ch?n m? h?nh. Chi ti?t v? gi?i h?n: [`docs/linear_regression_cv.md`](docs/linear_regression_cv.md).

### Bước 7C.3 — Báo cáo Linear Regression Temporal CV

Đã tạo báo cáo từ OOF và artifact 7C.2 đã lưu; không fit hoặc predict lại. Có 8 bảng phân tích và 12 biểu đồ; Notebook 06 có 36 cell, trong đó 17/17 code cell chạy thành công và 24 cell cũ được bảo toàn. Clipped mean-fold MAE là 53.520949 (population SD 10.925865), pooled OOF MAE là 53.515299. Mô hình chưa đạt mục tiêu giảm MAE 20% so với Hourly Mean và MAE vẫn cao hơn Hour × Workingday Mean. Đã xem trực tiếp đủ 12 biểu đồ và ghi nhận không còn lỗi bố cục đáng kể. Toàn suite đạt 477 passed; `pip check` sạch. Chưa chạy Random Forest/Gradient Boosting CV, tuning hay test; chưa chọn mô hình cuối; `academic_acceptance=false`. Chi tiết: [`docs/linear_regression_cv.md`](docs/linear_regression_cv.md).

### Bước 7C.4 — Nghiệm thu Linear Regression Temporal CV (2026-12-07)

Đã kiểm tra chỉ đọc 40 artifact nguồn (23 CSV, 5 JSON, 12 PNG), xác minh lại OOF, metrics, clipping, baseline alignment, fold membership, preprocessing evidence, 560 coefficient rows và Notebook 06. Metrics tính lại trực tiếp từ 5.251 OOF rows khớp artifact trong `rtol=atol=1e-10`. 12 biểu đồ khớp checksum với ảnh đã được QA trực quan ở 7C.3 nên tái sử dụng bằng chứng đó; không tạo lại hình. Acceptance: 19 PASS, 0 FAIL, 1 PENDING (academic acceptance). Tạo artifact manifest, acceptance checks, final report và handoff 7D.

Toàn suite hiện đạt 484 passed, 0 failed/skipped; thêm 7 test, giữ nguyên 477 node ID trước bước này. `pip check` sạch. Không fit/predict/refit, không chạy lại CV, không sửa Notebook 06, không dùng outer validation/test. Handoff chỉ cho phép chuẩn bị kỹ thuật Random Forest CV; chưa cho phép chạy CV, operational readiness=false và `academic_acceptance=false`. Nhóm vẫn cần hoàn thiện nhận định, xác minh giả định label availability và nguồn weather forecast vận hành.
# Bước 7D.1 — chuẩn bị Random Forest Temporal CV

Đã chuẩn bị Pipeline CV Random Forest cho schema 18 đặc trưng, các helper fit/predict/evaluate chỉ nhận dữ liệu do caller cung cấp, scorer clipped MAE và proposal tuning có giới hạn. Synthetic checks chạy bằng lệnh tường minh; chưa chạy CV hoặc tuning trên dữ liệu nghiên cứu. Xem [docs/random_forest_cv.md](docs/random_forest_cv.md). Readiness kỹ thuật cho reference CV không cấp quyền thực thi nghiên cứu; academic acceptance vẫn false.

Kết thúc bước: 32 synthetic preparation checks PASS; 11/11 pytest item mới và 495/495 test toàn suite PASS; 484 node ID cũ được giữ nguyên, không có node bị xóa. `pip check` sạch; 438/438 file được bảo vệ khớp SHA-256.

### B??c 7D.2 ? Random Forest reference Temporal CV

?? ch?y m?t l?n c?u h?nh tham chi?u tr?n 5 fold expanding-window, ch? d?ng outer-train (5.186?9.386 m?u train/fold; t?ng 5.251 OOF rows). M?i fold fit m?t pipeline m?i v?i RandomForestRegressor 100 c?y, `max_depth=None`, `max_features=1.0`, bootstrap, `random_state=42`, `n_jobs=2`. Clipped mean-fold MAE = 48.192181 (population SD 15.932146), pooled OOF MAE = 48.216571; m?c ti?u gi?m 20% so v?i Hourly Mean ??t ? c? hai ph?p t?ng h?p. ??y l? k?t qu? h?i c?u d?ng weather quan s?t; kh?ng ph?i b?ng ch?ng forecast weather v?n h?nh. Ch?a tuning, ch?a d?ng outer validation/test, ch?a ch?n m? h?nh cu?i; nghi?m thu h?c thu?t v? operational readiness v?n false. H? s? ? `outputs/cross_validation/random_forest/reference/`; th?c thi t??ng minh b?ng `python -m src.random_forest_cv_experiment --run-reference-cv` ch? khi c? ?y quy?n ri?ng cho l??t ch?y.

Ki?m tra cu?i 7D.2: 500/500 pytest passed, 0 failed/skipped; 5 item m?i, 495 node ID tr??c ?? ???c gi? nguy?n. `pip check` s?ch. Snapshot 454 protected paths: 449 hash kh?ng ??i, 5 thay ??i ch? l? t?i li?u ???c cho ph?p, 0 ???ng d?n thi?u/ngo?i ph?m vi. Chi ti?t: `outputs/verification/random_forest_cv_7d2_test_inventory.json` v? hai snapshot SHA-256 7D.2.

## B??c 7D.3 ? Random Forest Temporal CV tuning

?? ch?y danh s?ch c? ??nh 20 candidate tr?n 5 temporal folds c?a outer-train (100 candidate-fold evaluation). Candidate `rf_cv_017` ??ng ??u theo clipped mean-fold MAE: 47.440637 (population SD 16.231131), pooled OOF MAE 47.461034. C?u h?nh ?? xu?t ?? nh?m xem x?t ? b??c b?o c?o l? `n_estimators=100`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=0.5`; ch?a ph?i m? h?nh cu?i. Chi ti?t, checkpoints v? gi?i h?n xem [docs/random_forest_tuning.md](docs/random_forest_tuning.md). Kh?ng d?ng outer validation/test, kh?ng refit candidate ??ng ??u; nghi?m thu h?c thu?t v?n false.

## Random Forest Temporal CV — Bước 7D.4

Báo cáo 7D.4 tổng hợp 20 candidate × 5 fold từ OOF/checkpoint đã lưu; không fit hoặc predict lại. Báo cáo có 16 CSV, 1 report JSON và 20 biểu đồ PNG 300 DPI tại `outputs/cross_validation/random_forest/reporting/`. Notebook 06 đã bổ sung phần đọc các artifact này. `rf_cv_017` là best searched candidate trong phạm vi CV, chưa phải mô hình cuối; chưa đánh giá outer validation/test và chưa nghiệm thu học thuật. Xem [`docs/random_forest_cv_reporting.md`](docs/random_forest_cv_reporting.md).

### B??c 7D.5 ? nghi?m thu k? thu?t Random Forest CV
?? x?y d?ng `src/random_forest_cv_acceptance.py` ?? ki?m tra c?c artifact ?? l?u m? kh?ng fit/predict l?i. B?o c?o nghi?m thu, manifest, audit kh?i ph?c timestamp v? handoff n?m trong `outputs/cross_validation/random_forest/acceptance/`. Timestamp b? serialize t? row position ???c ?nh x? l?i ch? khi kh?p ch?nh x?c fold membership v? actual ??c l?p. K?t qu? l? nghi?m thu k? thu?t; `academic_acceptance=false`, kh?ng ??nh gi? outer validation/test v? kh?ng ch?y Gradient Boosting CV.

## K?t qu? nghi?m thu k? thu?t 7D.5

?? x?c minh 86 artifact t?ng h?p (9 preparation, 18 reference, 21 tuning summary, 38 reporting) v? 186 file v?t l? t?nh c? 100 checkpoint. L?i timestamp b?t ngu?n t? `pd.Timestamp(int)` di?n gi?i positional `RangeIndex` th?nh nanosecond k? t? epoch; fold boundary c?ng t?ng l?u row position. Acceptance kh?i ph?c metadata ri?ng trong b? nh?/artifact acceptance qua `(fold_id, row_identifier)` ??i chi?u ch?nh x?c membership c? th? t?, sau ?? ??i chi?u actual v?i Reference. To?n b? 100 checkpoint v? 105.020 OOF rows (bao g?m 5.251 d?ng c?a `rf_cv_017`) kh?p row identity, actual, prediction v? sai s?; artifact ngu?n kh?ng b? s?a.

T?o acceptance manifest, checks, timestamp alignment audit, recovery report, final report v? handoff. 20 PNG ?? ???c xem qua contact sheet; 10 h?nh quan tr?ng c?ng ???c m? ri?ng. Notebook 06 kh?ng ??i n?n t?i s? d?ng b?ng ch?ng 23/23 code cells th?nh c?ng. Regression tests timestamp d?ng fixture synthetic. Full suite: 532 passed, 0 failed, 0 skipped; 8 item m?i, b?o to?n 524 node ID c?. `pip check` s?ch. Handoff ch? cho ph?p chu?n b? Gradient Boosting CV khi ki?m tra k? thu?t v? SHA ??t; kh?ng cho ph?p ch?y CV/tuning. `academic_acceptance=false`; kh?ng d?ng outer validation/test, kh?ng refit v? kh?ng fit/predict nghi?n c?u trong 7D.5.

C?c gi?i h?n c?n l?i: candidate selection tr?n c?ng CV folds c? selection bias; weather l? quan s?t l?ch s?; gap=0 ph? thu?c gi? ??nh label availability c?a nh?m; schema 18 ??c tr?ng ch?a ph?i feature selection cu?i; tuned feature importance kh?ng c? do kh?ng refit; ch?a c? nghi?m thu h?c thu?t ho?c operational readiness.

## Gradient Boosting Temporal CV — chuẩn bị 7E.1

Đã chuẩn bị pipeline CV Gradient Boosting cho schema CV 18 đặc trưng, candidate proposal 30 cấu hình và hợp đồng checkpoint an toàn timestamp. Chỉ chạy kiểm tra synthetic; chưa chạy Gradient Boosting CV/tuning nghiên cứu. Chi tiết: [docs/gradient_boosting_cv.md](docs/gradient_boosting_cv.md). `academic_acceptance=false`.

## Gradient Boosting Temporal CV ? B??c 7E.2

?? th?c hi?n m?t l??t Reference CV h?i c?u tr?n ??ng 5 fold c?a outer-train b?ng c?u h?nh c? ??nh (100 boosting stages, learning rate 0.1, max depth 3, random state 42). K?t qu? clipped mean-fold MAE l? 50.175686 v? pooled OOF MAE l? 50.189490 tr?n 5.251 quan s?t. M?c ti?u gi?m 20% so v?i Hourly Mean ??t theo c? hai c?ch t?ng h?p; Hour ? Workingday Mean v?n c? MAE th?p h?n. Kh?ng d?ng outer validation/test, kh?ng tuning v? ch?a ch?n m? h?nh cu?i. Chi ti?t v? gi?i h?n t?i [docs/gradient_boosting_cv.md](docs/gradient_boosting_cv.md); artifact t?i `outputs/cross_validation/gradient_boosting/reference/`.

## Gradient Boosting Temporal CV tuning (7E.3)

?? ch?y 30 candidate tr?n 5 fold CV (145 fit/predict m?i v? 5 Reference checkpoint reuse). Candidate ??ng ??u theo mean fold clipped MAE l? `gb_cv_023` (47.476564); ??y l? k?t qu? t?m ki?m tr?n c?ng folds, ch?a ph?i m? h?nh cu?i. T?o 157.530 OOF rows, 15 CSV v? 6 JSON; 37 integrity checks PASS. To?n suite 566 passed; `pip check` s?ch. Kh?ng d?ng outer validation/test, kh?ng refit ho?c ch?n m? h?nh cu?i; xem [docs/gradient_boosting_tuning.md](docs/gradient_boosting_tuning.md).
SHA-256 b?o to?n 760/760 ???ng d?n; 5 thay ??i l? t?i li?u ???c ph?p, kh?ng c? thay ??i ngo?i ph?m vi.


## B??c 7E.4 ? B?o c?o Gradient Boosting CV

B?o c?o ???c t?ng h?p t? OOF, checkpoint v? c?c h? s? ?? l?u ? 7E.2?7E.3; b??c n?y kh?ng fit ho?c predict l?i m? h?nh. K?t qu? c? 30 candidate, 157.530 OOF rows, 18 b?ng CSV ph?n t?ch, 2 CSV manifest v? 18 bi?u ?? PNG 300 DPI. `gb_cv_023` ??ng ??u theo mean-fold clipped MAE 47,476564 rides/hour; kho?ng c?ch t?i candidate th? hai l? 0,059758. ??y l? best searched candidate tr?n c?ng n?m fold, kh?ng ph?i m? h?nh cu?i. T?m ph??ng ph?p ???c ??i chi?u tr?n 5.251 quan s?t OOF.

Notebook 06 c? 54 cell (28 code cells), ch?y th?nh c?ng 28/28 b?ng project `.venv`; 48 cell ngu?n tr??c ?? ???c gi? nguy?n. Full suite: 571 passed, 0 failed, 0 skipped; 5 node ID m?i v? to?n b? 566 node ID c? ???c gi?. `pip check` s?ch. Chi ti?t ? `outputs/cross_validation/gradient_boosting/reporting/` v? snapshot trong `outputs/verification/gradient_boosting_cv_7e4_*`. Kh?ng d?ng outer validation/test; `academic_acceptance=false`.

T?i li?u b?o c?o chi ti?t: [docs/gradient_boosting_cv_reporting.md](docs/gradient_boosting_cv_reporting.md).

### Gradient Boosting CV — nghiệm thu kỹ thuật 7E.5
Acceptance artifacts nằm tại `outputs/cross_validation/gradient_boosting/acceptance/`; hướng dẫn ở `docs/gradient_boosting_cv_acceptance.md`. OOF/metrics/timestamp được kiểm tra từ kết quả đã lưu. Có blocker: report 7E.4 ghi 300 logical evaluations trong khi execution evidence xác nhận 150 (300 là số dòng metrics raw/clipped). Vì vậy handoff 7F chưa sẵn sàng; không đánh giá outer validation/test và academic acceptance=false.
