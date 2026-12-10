# Nhật ký sử dụng công cụ AI

Tài liệu này hỗ trợ minh bạch và liêm chính học thuật. Mỗi lần dùng AI đáng kể, nhóm ghi một mục mới và tự kiểm chứng đầu ra trước khi sử dụng.

## Nguyên tắc

- Không đưa dữ liệu cá nhân, bí mật hoặc thông tin đăng nhập vào công cụ AI.
- Không coi đầu ra AI là nguồn học thuật; mọi tuyên bố cần được kiểm tra bằng dữ liệu/tài liệu phù hợp.
- Nhóm phải hiểu, chỉnh sửa và có khả năng giải thích nội dung đã dùng.
- Ghi rõ nội dung nào được giữ, sửa hoặc loại bỏ và cách kiểm chứng.

## Nhật ký

| Ngày | Công cụ | Mục đích / prompt tóm tắt | Đầu ra đã dùng | Cách nhóm kiểm chứng / chỉnh sửa | Người xác nhận |
|---|---|---|---|---|---|
| 2026-11-27 | Codex | Hỗ trợ Bước 1: kiểm tra cấu trúc, tạo khung xác định bài toán và tài liệu quản trị | `README.md`, `AGENTS.md`, `.gitignore`, các tài liệu trong `docs/` | Cần đối chiếu yêu cầu giảng viên, mô tả UCI và viết lại theo hiểu biết của nhóm | Chưa xác nhận |
| 2026-11-27 | Codex | Hỗ trợ Bước 2: kiểm tra raw chỉ đọc, xác minh nguồn, tạo khung mã/notebook và tài liệu | `src/`, notebook, `docs/data_*`; chưa hoàn thiện các hàm TODO hoặc tạo báo cáo chính thức | Đã đối chiếu Readme/UCI và chạy kiểm tra Pandas đọc-only; nhóm phải hoàn thiện, chạy và giải thích mã | Chưa xác nhận |
| 2026-11-27 | Codex | Hoàn thiện kỹ thuật Bước 2 theo yêu cầu nhóm: triển khai 4 hàm, viết test, chạy báo cáo và notebook | `src/data_inspection.py`, `tests/test_data_inspection.py`, notebook, 3 báo cáo, tài liệu tiến độ | Chương trình chạy thành công; 11/11 test passed; checksum raw trước/sau khớp. Nhóm phải đọc, tự viết nhận xét và giải thích mã khi vấn đáp | Chưa xác nhận |
| 2026-11-27 | Nhóm + Codex | Nhóm chạy kiểm thử Bước 2 trực tiếp trong Terminal VS Code | 11/11 test và kiểm thử JSON riêng thành công bằng `.venv` | Nhóm đã thông báo kết quả; vẫn cần tự hoàn thiện nhận xét học thuật | Chưa điền tên |
| 2026-11-27 | Codex | Hỗ trợ kỹ thuật Bước 3: triển khai quy trình làm sạch có kiểm soát, test, báo cáo và notebook | `src/data_cleaning.py`, test, notebook, processed CSV, 6 báo cáo và tài liệu | 26/26 test passed; checksum raw khớp; từng `cnt` bảo toàn theo `instant`. Nhóm phải đọc, chỉnh sửa nhận xét và giải thích mã/quyết định | Chưa xác nhận |
| 2026-11-27 | Codex | Hỗ trợ Bước 4 phần A: kiểm tra cleaned data, thiết kế mốc thời gian, phạm vi EDA, khung module/test/notebook/tài liệu | `src/eda.py`, `tests/test_eda.py`, notebook 03, `eda_scope.json`, `docs/eda.md` | 34/34 test hiện tại passed. Nhóm phải trực tiếp hoàn thiện phần B-E, tạo biểu đồ và viết nhận định | Chưa xác nhận |
| 2026-11-27 | Codex | Hướng dẫn B1, không viết thay phân tích chính | Docstring/khung hai hàm, `docs/eda_part_b1_guide.md`, notebook B1 | Nhóm phải viết thân hàm, bổ sung test, chạy train thật và tự nhận xét trước khi sang B2 | Chưa xác nhận |
| 2026-11-27 | Codex | Theo yêu cầu mới của nhóm, hỗ trợ triển khai kỹ thuật EDA Phần B | Hàm tổng hợp/vẽ 01-04 trong `src/eda.py`, test, 6 CSV, 4 PNG, notebook và tài liệu | Chạy module và toàn bộ test; kiểm tra train-only, bảng 7×24, tổng count, checksum và trực quan PNG. Nhóm phải đọc hiểu mã và tự viết/xác nhận nhận định | Chưa xác nhận |
| 2026-11-27 | Codex | Hỗ trợ triển khai kỹ thuật EDA Phần C theo yêu cầu nhóm | Thống kê nhóm, tương quan, binning, biểu đồ 05-09, 6 CSV, test, notebook và tài liệu | Kiểm tra train-only, tổng count, cặp hợp lệ, nhóm hiếm, PNG và checksum. Nhóm phải đọc hiểu mã, không diễn giải tương quan thành nhân quả và tự viết nhận định | Chưa xác nhận |
| 2026-11-27 | Codex | Hỗ trợ triển khai kỹ thuật EDA Phần D | Kiểm tra lịch, thống kê workingday/holiday, ma trận tương quan, biểu đồ 10-12, test, notebook và tài liệu | Kiểm tra train-only, leakage, pair counts, PNG và checksum. Nhóm phải tự viết nhận định và quyết định giả thuyết đặc trưng | Chưa xác nhận |
| 2026-11-27 | Codex | Hỗ trợ kỹ thuật EDA Phần E | Kiểm kê đầu ra, tổng hợp bằng chứng, tạo `eda_observations.csv`, `feature_evidence.csv`, `eda_report.json`, test, notebook và tài liệu | Bằng chứng lấy từ train và các CSV thực tế; 52/52 test passed; 12/12 PNG được xem trực tiếp; phần mềm bảo toàn nội dung nhóm nhập. Nhóm phải tự viết 12 nhận định, quyết định ứng viên và nghiệm thu học thuật | Chưa xác nhận |
| 2026-11-27 | Codex | Điều tra 47 passed/5 pytest errors | Kiểm tra interpreter, pip, traceback, ACL và đúng năm test dùng `tmp_path`; chạy module và hai lượt pytest | Xác định `.pytest_tmp` do `CodexSandboxOffline` sở hữu khiến Terminal tài khoản khác không thể setup fixture. Không nới assertion hoặc sửa dữ liệu; hai lượt đạt 52/52 và thư mục tạm được dọn để người dùng tự tạo lại | Chưa xác nhận |
| 2026-12-03 | Codex | Hỗ trợ kỹ thuật Bước 5 Phần A: chia dữ liệu theo ranh giới thời gian, kiểm tra schema/leakage, tạo X/y trong bộ nhớ, báo cáo và kiểm thử | src/data_splitting.py, tests/test_data_splitting.py, notebook 04, docs/feature_engineering.md, báo cáo dưới outputs/preprocessing/ | Module chạy thành công trên 17.379 dòng; notebook có 3/3 code cell chạy bằng Python 3.13.7 của .venv; pytest toàn dự án 66/66 passed; checksum raw, cleaned và eda_scope khớp. Nhóm cần đọc hiểu mã, xác nhận schema/khả năng có sẵn của biến khi dự báo và tự nghiệm thu. Chưa thực hiện Phần B/Bước 6 | Chưa xác nhận |
| YYYY-MM-DD | Tên công cụ | Mô tả ngắn | Tệp/đoạn nội dung | Nguồn, phép thử hoặc rà soát thủ công | Họ tên |

## Câu hỏi tự kiểm tra trước khi nộp

- Nhóm có giải thích được mọi công thức, quyết định và đoạn mã không?
- Các số liệu/kết quả có thực sự được tạo từ quy trình đã mô tả không?
- Nguồn tham khảo có tồn tại và được trích dẫn đúng không?
- Đã phân biệt đề xuất của AI với quyết định của nhóm chưa?

# Ghi nhận hỗ trợ AI — 2026-12-03, Bước 5 Phần B

Codex hỗ trợ triển khai `src/feature_engineering.py`, 42 kiểm thử đơn vị mới, các báo cáo CSV/JSON, hai hình minh họa, cập nhật Phần B trong notebook 04 và tài liệu. Hỗ trợ gồm kiểm tra miền đầu vào, các phép biến đổi lịch đã nêu, xác minh index/schema/leakage, tích hợp trên ba tập, chạy module và chạy toàn bộ test. Một cell notebook ban đầu gọi `.to_frame()` trên số nguyên; đã sửa thành DataFrame một hàng rồi chạy lại notebook thành công.

Xác minh trong phiên này: module chạy thành công; toàn bộ suite có 108 test passed; notebook có 8 code cell được thực thi bằng Python 3.13.7 của `.venv`; hai PNG mới được mở kiểm tra trực tiếp. Các giá trị mô tả cửa sổ giờ được tính từ train. Không sửa raw/cleaned và không thực hiện encoding, scaling, fit bộ tiền xử lý hoặc huấn luyện.

Nhóm phải trực tiếp đọc và giải thích mã, rà soát kết quả/bằng chứng, quyết định có giữ các đặc trưng ứng viên hay không, hoàn thiện nhận định học thuật và cập nhật danh tính/xác nhận của thành viên. Trạng thái review vẫn chờ nhóm; Codex không xác nhận thay nhóm.

# Ghi nhận hỗ trợ AI — 2026-12-03, Bước 5 Phần C

Codex hỗ trợ xây dựng `src/preprocessing.py`, 31 test mới trong `tests/test_preprocessing.py`, các bảng encoding/scaling và tên cột, báo cáo JSON, hai biểu đồ, bổ sung mục C1–C10 vào notebook 04, và cập nhật tài liệu. Encoder One-Hot và StandardScaler chỉ được fit trên categorical/numerical của train; validation/test chỉ được transform để kiểm tra kỹ thuật. Không lưu ma trận biến đổi, không tạo Pipeline/ColumnTransformer và không huấn luyện mô hình.

Đã chạy `.\.venv\Scripts\python.exe -m src.preprocessing` thành công với Python 3.13.7 và scikit-learn 1.9.1; toàn bộ suite đạt 139/139 test; notebook có 18/18 code cell thực thi không lỗi; hai biểu đồ mới được mở kiểm tra trực tiếp. Báo cáo kỹ thuật được cập nhật từ kết quả chạy này. Checksum của 13 đầu vào được bảo vệ khớp trước/sau lần chạy module.

Nhóm cần tự giải thích, rà soát và xác nhận các lựa chọn tiền xử lý; đặc biệt là biểu diễn category hợp lệ chưa gặp, cấu hình ứng viên cho mô hình tuyến tính/cây và nguy cơ đặc trưng dư thừa/đa cộng tuyến. Trạng thái student review vẫn pending và academic review vẫn false; Codex không xác nhận thay nhóm.

# Ghi nhận hỗ trợ AI — 2026-12-03, Bước 5 Phần D

Codex hỗ trợ tạo `src/preprocessing_pipeline.py` với transformer sklearn bọc Feature Engineering hiện có, factory `ColumnTransformer` và hai Pipeline tiền xử lý (linear/tree); bổ sung 30 test trong `tests/test_preprocessing_pipeline.py`; xuất bảng cấu hình/shape/tên cột/bộ nhớ, báo cáo JSON và hai hình; cập nhật phần D của notebook 04 và tài liệu. Không thêm estimator hồi quy, không truyền target, không lưu ma trận transformed. Mỗi Pipeline chỉ fit trên X_train; validation/test chỉ transform để kiểm tra kỹ thuật. Có kiểm tra tương đương với thành phần Phần C, clone và trạng thái fit riêng bằng fold synthetic.

Xác minh trong phiên này: module chạy thành công trên 10.437 dòng train; mỗi cấu hình tạo CSR 116 cột cho train/validation/test; 30 test Phần D passed và toàn suite đạt 169/169; notebook có 28/28 code cell thực thi không lỗi bằng Python 3.13.7 trong `.venv`; hai hình mới được mở kiểm tra trực tiếp; checksum 18 file dữ liệu/báo cáo đầu vào khớp trước/sau. Một lần chạy notebook ban đầu không thành công do kernel spec và working directory; đã dùng kernel tạm trỏ rõ tới `.venv`, thêm cell tìm project root và chạy lại thành công. Không ghi lần chạy lỗi thành công.

Nhóm cần đọc/giải thích vai trò transformer và từng nhánh, lý do fit-train-only, category hợp lệ chưa gặp, sparse output, cấu hình tuyến tính/cây và cách clone Pipeline trong từng fold thời gian; đồng thời tự xác nhận các lựa chọn. `student_review_pending` vẫn đúng, `academic_review_complete` vẫn false. Phần E/Bước 6 chưa thực hiện.

# Ghi nhận hỗ trợ AI — 2026-12-05, Bước 5 Phần E

Codex hỗ trợ tạo `src/preparation_reporting.py`, sáu đầu ra bàn giao mới trong `outputs/preprocessing/`, 11 kiểm thử đơn vị mới, bổ sung Phần E vào notebook 04 và cập nhật tài liệu tiến độ/bàn giao. Module đọc 16 báo cáo và kiểm tra 6 PNG A–D, xác nhận các mốc chia/schema, rồi tạo Pipeline mới để fit chỉ trên X_train và transform các tập nhằm kiểm tra cấu trúc. Không truyền y vào tiền xử lý, không xuất ma trận, không huấn luyện mô hình hoặc tính metric. Register giữ quyết định/trạng thái đã nhập và yêu cầu rà soát lại nếu bằng chứng đổi.

Kiểm chứng thực tế trong phiên: 12 test Phần E passed; toàn suite 181/181 test passed; `pip check` không báo dependency lỗi; notebook 04 có 38/38 code cell chạy thành công bằng Python `.venv` trong bản sao cô lập để bảo vệ báo cáo A–D; 6/6 PNG được mở kiểm tra; SHA-256 của 30/30 file đầu vào/báo cáo/hình cần bảo vệ khớp trước và sau. Có ghi chú trực quan: chú giải trong `02_peak_hour_features.png` che một phần đường nhu cầu cuối ngày; ảnh được giữ nguyên do thuộc đầu ra Phần A–D. Trạng thái nghiệm thu học thuật vẫn do nhóm quyết định; Codex không điền tên, quyết định hoặc xác nhận thay nhóm. PDF hướng dẫn chưa trích xuất được trong môi trường hiện tại (không có công cụ/thư viện đọc PDF sẵn dùng và không cài thêm); các quy tắc đã cung cấp trong `AGENTS.md` được áp dụng, không suy diễn nội dung PDF chưa đọc.

# Ghi nhận hỗ trợ AI — 2026-12-05, Bước 6 Phần A

Codex rà soát điều kiện Bước 5, xác minh `feature_decision_register.csv` có 20 đặc trưng, đối chiếu weighted mean train từ các bảng season/weather/workingday/holiday/peak-window với mean `cnt` trực tiếp, và chỉnh riêng vị trí legend của `02_peak_hour_features.png`. Dữ liệu và quy tắc không đổi; ảnh được mở kiểm tra lại và checksum/manifest liên quan được cập nhật. Codex bổ sung `src/metrics.py`, `src/baselines.py`, `tests/test_metrics.py`, `tests/test_baselines.py`, notebook 05 và tài liệu baseline. Ba baseline chỉ fit trên train; metric được tính cho train và validation. Không dự đoán/đánh giá test, không huấn luyện mô hình học máy.

Kiểm tra thực tế: trước triển khai có 181/181 test passed; sau triển khai toàn suite có 208/208 test passed bằng Python 3.13.7 trong `.venv`; `pip check` không báo dependency lỗi. Module baseline chạy thành công, notebook 05 có 5/5 code cell thực thi không lỗi, và năm biểu đồ mới được mở kiểm tra trực quan. Một lỗi kỹ thuật ở cột `reference_mae` của phép so sánh Hour × Workingday với Hourly Mean đã được sửa; regression test mới xác nhận MAE tham chiếu và phần trăm cải thiện cùng dùng đúng baseline. SHA-256 hiện tại của `hour.csv`, `day.csv`, `Readme.txt` và `hour_cleaned.csv` khớp các giá trị đã ghi nhận trước Bước 6A. Báo cáo kỹ thuật ghi 208 passed; `student_review_pending` vẫn true và `academic_review_complete` vẫn false.

Nhóm cần tự đọc/giải thích mã và kết quả, tự hoàn thiện nhận định trong `baseline_observations.csv`, kiểm tra hình và xác nhận các quyết định học thuật. Codex không xác nhận thay nhóm. Tài liệu PDF hướng dẫn giảng viên chưa trích xuất được trong môi trường hiện tại; không suy diễn nội dung PDF chưa đọc.

# Ghi nhận hỗ trợ AI — 2026-12-05, tiền kiểm Bước 6 Phần B

Codex kiểm tra các artifact 6A, xác nhận feature decision register có 20 ứng viên và chưa có `student_decision` nào được nhóm nhập; bảy weighted mean train từ bảng season, weather, workingday, holiday, peak-window, hourly và hour × workingday đều khớp mean train trực tiếp. Sáu phép so sánh trong `baseline_improvement.csv` khớp lại với metric nguồn. Kiểm kê có 6 CSV, 1 JSON và 5 PNG; checksum ảnh cao điểm khớp manifest. Codex sửa thông báo inventory để nêu riêng số CSV và JSON. Module baseline chạy và toàn suite đạt 208/208 test; `pip check` sạch. Trong 79 file dữ liệu/EDA/preprocessing/baseline được băm, chỉ `baseline_report.json` được cập nhật để ghi artifact JSON cùng kết quả pytest thực tế; các dữ liệu raw, cleaned, EDA và preprocessing khác không đổi.

Codex chưa tạo, fit hoặc đánh giá Linear Regression. Quy định `AGENTS.md` đặt AI ở vai trò trợ giảng và yêu cầu nhóm trực tiếp hoàn thiện phần lập trình cốt lõi, phân tích và giải thích. Nhóm cần tự triển khai phần Pipeline huấn luyện/đánh giá cùng chính sách clipping, rồi có thể gửi mã để Codex review và hỗ trợ kiểm thử. Chưa đánh giá test, chưa chuyển sang Phần 6C.

# Ghi nhận hỗ trợ AI — 2026-12-05, Bước 6B.1

Codex đọc lại API chia tập, Feature Engineering, preprocessing và metrics; thêm `src/linear_regression_model.py` với factory tạo Pipeline mới/chưa fit (preprocessing hiện có + `LinearRegression(fit_intercept=True, positive=False)`), validation schema/index/leakage/giá trị hữu hạn cho X/y và helper clipping ứng viên chưa được tích hợp vào đánh giá. Ba hàm fit, predict và evaluate được để `NotImplementedError` có contract rõ; entry point chỉ thông báo trạng thái, không tải hoặc fit dữ liệu. Thêm `tests/test_linear_regression_model.py` với 28 kiểm tra trên synthetic data cho import, factory/clone, schema, leakage, alignment, target, không mutate và helper clipping. Không tạo output hoặc metric nghiên cứu.

Lần chạy entry point đầu tiên gặp `UnicodeEncodeError` do stdout Terminal Windows; đã cấu hình stdout UTF-8 và chạy lại thành công. Module chỉ báo trạng thái chưa huấn luyện; 28 test scaffold passed và toàn suite đạt 236/236 bằng `.venv`; `pip check` không có dependency lỗi. SHA-256 trước/sau khớp cho 79 file raw/cleaned/EDA/preprocessing/baseline; không có thư mục output Linear Regression. Nhóm phải tự hoàn thiện ba hàm cốt lõi, acceptance tests fit/predict trên synthetic data và quyết định có áp dụng clipping hay không. Không huấn luyện hoặc đánh giá test.

## Ghi nhận hỗ trợ AI — 2026-12-05, Bước 6B.2

Codex xác minh lại contract của module Linear Regression và API chia tập/preprocessing/metrics; chạy entry point mà không fit dữ liệu nghiên cứu; chạy toàn bộ 236 test hiện có và `pip check`; đối chiếu SHA-256 79 tệp được bảo vệ. Không sửa mã nguồn hoặc tạo metric. `fit_linear_regression`, `predict_with_diagnostics` và `evaluate_linear_regression` vẫn là TODO theo yêu cầu để nhóm trực tiếp hoàn thiện phần lập trình cốt lõi. Nhóm cần viết hàm đầu tiên, rồi gửi mã để review và kiểm thử synthetic trước khi xem xét chạy trên train. Chưa đánh giá validation/test và không thay đổi trạng thái nghiệm thu học thuật.

## Ghi nhận hỗ trợ AI — 2026-12-05, review Bước 6B.2.1

Codex kiểm tra mã thực tế và phát hiện `fit_linear_regression()` vẫn là `NotImplementedError`; không thay phần cốt lõi nhóm cần viết. Chạy 28 test hiện hữu của module và 236 test toàn suite. Smoke test độc lập trên synthetic data qua Pipeline factory xác nhận preprocessing tạo CSR `(48, 116)`, LinearRegression fit được và predict đúng kích thước với hệ số hữu hạn. Lời gọi `fit_linear_regression()` vẫn thất bại đúng như trạng thái TODO. Vì chưa có implementation để kiểm tra, không thêm acceptance tests sẽ thất bại chỉ do placeholder; chưa fit dữ liệu nghiên cứu, không metric/test evaluation. `pip check` sạch, 79 checksum được bảo vệ không đổi. Nhóm cần viết `fit_linear_regression()` và gửi mã để review tiếp.

## Cập nhật hỗ trợ AI — review Bước 6B.2.1 (2026-12-05)

Sau khi nhóm bổ sung phần fit vào `fit_linear_regression()`, Codex review luồng validation → tạo Pipeline mới → fit đúng X_train/y_train → trả Pipeline. Codex thêm 3 acceptance test function dùng synthetic data, kiểm tra fitted state, hệ số và dự đoán hữu hạn, đầu ra CSR, estimator độc lập, phạm vi học encoder/scaler, bảo toàn đầu vào, cùng lỗi schema/index/target. Phát hiện ban đầu trong test alignment do test chỉ đổi tên index chứ không đổi nhãn; đã sửa test để tạo index thực sự lệch. Kết quả cuối: 31 test module và 239 test toàn suite passed; `pip check` sạch. Không fit dataset nghiên cứu, không tạo metric hoặc đánh giá test. `predict_with_diagnostics()` và `evaluate_linear_regression()` không bị sửa; quyết định học thuật vẫn chờ nhóm.

## Ghi nhận hỗ trợ AI — 2026-12-06, Bước 6B.2.2

Codex chuyển yêu cầu thuật toán do nhóm cung cấp thành implementation trực tiếp của `predict_with_diagnostics()` trong workspace, thêm `check_is_fitted`, validation schema, kiểm tra output prediction, giữ index cho Series raw/clipped, và tính 10 diagnostics không làm tròn. Codex thêm 9 ca acceptance synthetic trong test module; một ca kiểm tra prediction không fit lại và fitted coefficients/encoder/scaler không đổi. Chạy module để xác minh entry point, test module 40/40 passed, toàn suite 248/248 passed, `pip check` sạch; hash 79 artifact bảo vệ khớp. Không huấn luyện dataset nghiên cứu, tạo metric thực nghiệm hoặc đánh giá test. Nhóm cần đọc, kiểm chứng, chỉnh sửa theo hiểu biết và giải thích mã; bản ghi này nêu rõ phần code được Codex hỗ trợ. Chưa xác nhận clipping là chính sách metric chính; `evaluate_linear_regression()` còn chờ nhóm. Không trích xuất được PDF hướng dẫn trong môi trường hiện tại do thiếu pypdf/pdfplumber/PyMuPDF/Poppler; ghi nhận này dựa trên `AGENTS.md`, `README.md` và `docs/AI_USAGE.md`, không khẳng định nội dung PDF.

## Ghi nhận hỗ trợ AI — 2026-12-06, Bước 6B.2.3

Theo thuật toán và quyết định do nhóm cung cấp, Codex triển khai trực tiếp `evaluate_linear_regression()` và acceptance tests synthetic. Hàm tái sử dụng `validate_regression_inputs()`/`calculate_regression_metrics()`, kiểm tra split train/validation, căn index của ba Series, target không âm, clipped prediction không âm và đúng phép max(raw, 0); kết quả chứa raw metrics và clipped metrics riêng, gồm cả trạng thái R² không xác định. Lượt test đầu có hai lỗi `NameError` do test thiếu import `calculate_regression_metrics`; đã thêm import đúng và chạy lại. Kết quả cuối: test module 51 passed, toàn suite 259 passed, `pip check` sạch; entry point chạy không nạp/fit dữ liệu nghiên cứu; 79 checksum được bảo vệ khớp. Không tạo metric nghiên cứu hoặc đánh giá test. Việc clipped metrics có được dùng làm chính sách đánh giá chính vẫn do nhóm xác nhận. Nhóm cần kiểm chứng, chỉnh theo hiểu biết và giải thích mã; Evaluate không tự tạo nghiệm thu học thuật.


## Ghi nhận hỗ trợ AI — 2026-12-06, chuẩn hóa hướng dẫn giảng viên

Codex dùng `pdftotext -layout` có sẵn trong Git for Windows để trích xuất hướng dẫn PDF; không cài thư viện, không thay đổi `.venv`/`requirements.txt`, không sửa PDF gốc. Toàn bộ văn bản trích xuất của 3 trang được đưa vào `document/Huong_Dan_Do_An_CuoiKy.md`, phân trang và kiểm tra nội dung sau chuyển đổi; bảng được giữ bằng bố cục văn bản cố định. Một glyph bullet riêng của PDF (U+F0B7) được ánh xạ thành ký tự bullet hiển thị `•`. Việc kiểm tra này xác nhận văn bản, chưa phải xác minh render trực quan. Codex đối chiếu nội dung với AGENTS.md, README.md, tài liệu tiến độ, problem definition và nhật ký AI; phát hiện README có trạng thái cũ rồi cập nhật. Nhóm cần kiểm tra bản trích xuất với PDF gốc, xác nhận những quyết định và tự hoàn thiện các phần nghiên cứu/báo cáo theo hướng dẫn giảng viên. Không chạy lại pytest vì không thay đổi mã nguồn.


## Ghi nhận hỗ trợ AI — 2026-12-06, Bước 6B.2.4

Nhóm cung cấp trước quyết định dùng clipped prediction làm kết quả chính cho thử nghiệm đầu, MAE chính/RMSE và R² bổ sung, giữ raw metrics để đối chiếu, cùng schema ứng viên cố định 20 đặc trưng. Codex rà soát feature register, modeling handoff, bằng chứng EDA/preprocessing; tích hợp luồng chạy vào src/linear_regression_model.py; tái sử dụng API Fit, Predict, Evaluate, temporal split, metrics và baseline; tạo các CSV/JSON kết quả; bổ sung acceptance tests và sửa lỗi kỹ thuật. Không thay đổi quyết định/nhận định của sinh viên trong register.

Lần chạy thực tế fit Pipeline chỉ trên 10.437 dòng train, predict/evaluate train và 3.478 dòng validation; không tạo dự đoán hoặc metric test. Kết quả validation clipped: MAE 103.490650, RMSE 142.394524, R² 0.564055; mức giảm MAE 22.827684% so với Hourly Mean trên cùng split. Chi tiết nằm trong outputs/models/linear_regression/linear_regression_training_report.json và các CSV cạnh đó. Test module đạt 55, toàn suite đạt 263, pip check sạch; 79 checksum được bảo vệ không đổi.

Sáu mục feature (hr, weekday, workingday, is_weekend, is_rush_hour, day_period) được register đánh dấu evidence changed. Snapshot số liệu trước đó không có trong register nên Codex không thể dựng lại chênh lệch cũ-mới; nhóm vẫn cần xem xét và xác nhận quyết định cuối. Nhóm cần tự đọc/kiểm chứng mã, giải thích metric và giới hạn, viết nhận định nghiên cứu và nghiệm thu theo yêu cầu giảng viên. Đây là trạng thái kỹ thuật, không xác nhận nghiệm thu học thuật thay nhóm.

## Ghi nhận hỗ trợ AI — 2026-12-06, Bước 6B.3

Theo chính sách clipping và phạm vi đặc trưng nhóm đã xác định, Codex tạo `src/linear_regression_reporting.py` để kiểm tra lại năm artifact huấn luyện, tính lại metric từ validation prediction, đối chiếu timestamp/actual với Baseline, tái fit cấu hình Linear Regression chỉ trên train để trích hệ số và xác minh hệ số/dự đoán khớp artifact ban đầu. Codex tạo CSV hệ số, 12 dòng câu hỏi/bằng chứng để nhóm tự nhận định, JSON tổng hợp strict và sáu PNG. Không dùng test và không ghi nhận định học thuật thay nhóm.

Codex cập nhật notebook 05 theo hướng đọc artifact đã có, thêm nội dung Linear Regression và xác minh các code cell thực thi; cập nhật tài liệu tiến độ và tài liệu phương pháp; bổ sung kiểm thử báo cáo trên dữ liệu synthetic, gồm kiểm tra khoảng trống giờ thiếu. Fixture ban đầu chưa đủ trường chẩn đoán và dữ liệu giờ không liên tiếp; đã sửa fixture/kiểm thử để phản ánh đúng contract, không thay đổi dữ liệu nghiên cứu. Sáu PNG được xem trực tiếp để kiểm tra nhãn, bố cục, legend, nguồn và khoảng thời gian. Nhóm vẫn phải tự giải thích kết quả, xem xét sáu mục bằng chứng cũ thiếu snapshot, viết nhận định trong `linear_regression_observations.csv`, kiểm chứng nội dung notebook/tài liệu và nghiệm thu học thuật.



# Ghi nhận hỗ trợ AI — 2026-12-06, Bước 6B.4

Codex hỗ trợ xây dựng src/linear_regression_acceptance.py và năm kiểm thử tổng hợp trong tests/test_linear_regression_acceptance.py; sửa các điểm kỹ thuật của bộ kiểm tra (đọc đúng cấu trúc ranh giới trong eda_scope.json, kiểm tra bằng AST thay vì dò comment, xác nhận đúng 14 artifact, xác minh metadata 300 DPI và đối chiếu tên coefficient với schema dù bảng được xếp hạng theo độ lớn). Bộ nghiệm thu chỉ đọc artifact đã lưu, không fit/predict/evaluate lại và không dùng test. Codex tạo manifest 14 artifact, bảng 22 kiểm tra, handoff JSON và final report JSON; đối chiếu 93 checksum trước/sau; chạy toàn suite 274 test và pip check; cập nhật README cùng tài liệu tiến độ/mô hình.

Nhóm vẫn phải rà soát các quyết định đặc trưng, tự viết nhận định trong 12 mục quan sát, hiểu/kiểm chứng mã và kết quả, đồng thời hoàn tất nghiệm thu theo hướng dẫn giảng viên. Không ghi nhận nhóm đã nghiệm thu học thuật.


## Ghi nhận hỗ trợ AI — Bước 6C.1 (2026-12-06)

Codex kiểm tra các API preprocessing, validation, clipping và metrics hiện có; tạo module Random Forest dùng lại tree preprocessing và helper chung; bổ sung 16 kiểm thử trên fixture synthetic cho factory/clone, fit, sparse preprocessing, validation, predict/clipping/diagnostics, evaluate và tính lặp lại; cập nhật tài liệu. Toàn suite đạt 290 test. Entrypoint không nạp dữ liệu nghiên cứu hoặc fit mô hình nghiên cứu.

Nhóm phải đọc, kiểm chứng và có thể chỉnh sửa mã; tự rà soát quyết định 20 đặc trưng và diễn giải học thuật. Không ghi nhận nghiệm thu thay nhóm.

## Ghi nhận hỗ trợ AI — Bước 6C.2 (2026-12-06)

Sau khi nhóm xác nhận schema 20 đặc trưng và clipping cho thí nghiệm ban đầu, Codex tích hợp chế độ `--run-experiment`, tái sử dụng pipeline/model/metrics, chạy fit train-only, predict/evaluate train và validation, tạo sáu CSV cùng báo cáo JSON, và bổ sung sáu test reporting synthetic. Toàn suite đạt 296 test; pip check sạch; checksum 101 file bảo vệ khớp. Các metric trong báo cáo đến từ lần chạy nghiên cứu thực tế trên train/validation, không phải fixture. Test không được đánh giá.

Nhóm cung cấp và xác nhận quyết định phương pháp; nhóm vẫn chịu trách nhiệm kiểm chứng/giải thích mã và kết quả, rà soát feature evidence, tự viết nhận định và nghiệm thu. Feature Decision Register không bị sửa; academic acceptance vẫn false.

## Ghi nhận hỗ trợ AI — Bước 6C.3 (2026-12-06)

Codex kiểm tra bảy artifact huấn luyện Random Forest, bổ sung reporting cho feature importance chi tiết/tổng hợp, thống kê cây, generalization comparison, bảng câu hỏi, JSON và 10 biểu đồ; cập nhật notebook 05 để đọc artifact đã xác minh thay vì fit lại. Do estimator không được lưu, Codex tái dựng đúng cấu hình đúng một lần trên train để trích thuộc tính đã fit; prediction validation khớp artifact gốc (max absolute difference 0), metrics train/validation khớp trong tolerance 1e-10. Bảy artifact gốc được bảo toàn. Codex bổ sung kiểm thử synthetic và cập nhật tài liệu. Reporting module đạt 7/7; toàn suite đạt 297/297; `pip check` sạch; notebook 05 có 12/12 code cell thực thi không lỗi; 10 PNG được xem trực quan; SHA-256 của 108 file bảo vệ khớp.

Nhóm cần đọc/kiểm chứng code, tự hoàn thiện diễn giải trong observations, xem xét giới hạn impurity importance, rà soát quyết định đặc trưng và nghiệm thu học thuật. Không đánh giá test, không tuning/CV, không feature selection, không chọn mô hình cuối ở phần này.

## Ghi nhận hỗ trợ AI — Bước 6C.4 (2026-12-06)

Codex tạo `src/random_forest_acceptance.py` và bốn test kiểm tra manifest 23 artifact, JSON nghiêm ngặt và inventory 101 file bảo vệ. Module chỉ đọc/hash artifact, tính lại validation metrics từ prediction đã lưu, kiểm tra schema, tree/importance, notebook và tạo manifest, acceptance table, test inventory, handoff và final report; không fit/predict hoặc đánh giá test. Acceptance test ban đầu phát hiện assertion DPI đòi đúng 300 tuyệt đối; đã sửa thành dung sai phù hợp metadata PNG. Kết quả cuối: 301 test passed, 0 failed/skipped; pip check sạch; 22 PASS, 0 FAIL, 4 PENDING. Snapshot 129 file từ đầu đến cuối khớp SHA-256.

Codex xác định sai khác số test: mốc báo cáo C6.2 là 296/22 RF tests; collect-only trước C6.4 thực tế là 297 và hai module RF có 23 items. C6.4 bổ sung 4 item, tổng hiện tại 301. Không có Git/snapshot lịch sử đọc được để xác minh; `.pytest_tmp` bị từ chối truy cập nên không được kiểm tra nội dung danh sách cũ hoặc truy nguyên câu ghi “6 test mới” ở C6.3; không có bằng chứng mất test nhưng không thể khẳng định tuyệt đối. Handoff giữ PENDING cho phần lịch sử này, các quyết định đặc trưng, nhận định sinh viên và nghiệm thu học thuật.

## Ghi nhận hỗ trợ AI — Bước 6D.1 (2026-12-06)

Codex kiểm tra hướng dẫn giảng viên, AGENTS.md và các API preprocessing/validation/metrics của dự án; lưu snapshot 301 pytest node ID và SHA-256 trước thay đổi; tạo `src/gradient_boosting_model.py`, 29 pytest items synthetic và `docs/gradient_boosting.md`; cập nhật README, tiến độ và nhật ký này. Toàn suite đạt 330 passed, 0 failed, 0 skipped; module Gradient Boosting đạt 29/29; `pip check` sạch; 301 node ID cũ còn nguyên và không có node ID bị xóa/đổi tên; 136/136 file bảo vệ khớp SHA-256. Module tái sử dụng tree preprocessing, validator/clipping và metrics hiện có; test xác minh factory/clone, CSR, fit riêng, category học theo dữ liệu fit, schema/leakage, predict/clipping/diagnostics và evaluate. Kiểm tra API sklearn 1.9.1 cho thấy `criterion` deprecated và không có tác dụng; tham số được bỏ khỏi constructor để tránh FutureWarning, giữ mặc định estimator. Chưa dùng dữ liệu nghiên cứu, chưa tạo metric nghiên cứu, không thay đổi Random Forest handoff hoặc các hồ sơ trước.

Nhóm cần đọc, kiểm chứng và có thể chỉnh sửa/giải thích module; xác nhận schema và chính sách đánh giá riêng trước 6D.2; tự phân tích kết quả sau khi có thí nghiệm và nghiệm thu học thuật. Các kiểm thử synthetic không chứng minh hiệu năng nghiên cứu.

## Ghi nhận hỗ trợ AI — Bước 6D.2 (2026-12-06)

Codex rà soát API Gradient Boosting và artifact nguồn, lưu snapshot 330 pytest node ID cùng inventory SHA-256 trước chỉnh sửa, triển khai reporting/orchestration cho lần chạy tường minh và bổ sung 10 test tổng hợp. Hai kiểm tra tiền kiểm đầu tiên dừng trước fit: một điều kiện đọc cờ học thuật sai cấp trong báo cáo Random Forest; một điều kiện ghép schema đếm lặp 11 đặc trưng gốc vốn đã nằm trong danh sách 20 đặc trưng engineered. Codex điều chỉnh cách đọc theo cấu trúc artifact thực tế và chạy lại tiền kiểm. Thí nghiệm cuối cùng fit một lần trên train; test không được tạo X/y, predict hoặc tính metric.

Codex hỗ trợ tạo 7 CSV và 1 JSON, kiểm tra cấu hình/matrix/diagnostics và đối chiếu Baseline, Linear Regression, Random Forest. Kiểm thử mới dùng dữ liệu synthetic; lần chạy đầu có một assertion expected sai số học (20 − 18,25), được sửa thành 1,75 và test chạy lại đạt. Nhóm cần đọc/kiểm chứng mã nguồn, kết quả, phép so sánh và hoàn thiện diễn giải học thuật. Random Forest handoff vẫn PENDING; schema được xác nhận chỉ áp dụng cho thí nghiệm Gradient Boosting ban đầu; `academic_acceptance=false`.

Kết quả kiểm chứng cuối: 330 node ID trước và 342 sau; 12 reporting test mới, không có node ID cũ bị xóa. Toàn suite đạt 342 passed, không failed/skipped; `pip check` sạch. 136 file được bảo vệ giữ nguyên SHA-256. Các file dữ liệu và artifact của Baseline, Linear Regression, Random Forest không bị sửa; một tài liệu Gradient Boosting được cập nhật để ghi kết quả thực nghiệm.



## Ghi nhận hỗ trợ AI — Bước 6D.3 (2026-12-06)

Codex hỗ trợ mở rộng src/gradient_boosting_reporting.py, tạo các bảng importance/tree/loss/staged/generalization, 16 câu hỏi bằng chứng, 11 biểu đồ, report JSON; tích hợp Notebook 05 đọc artifact và thêm 4 synthetic tests. Hai lượt reporting đầu fit train rồi dừng sau fit do thuộc tính loss_ không có và giả định sai tên cột improvement; lượt thứ ba hoàn tất train-only, validation prediction khớp artifact (max absolute difference 0). Tổng cộng ba reconstruction fit calls; 8 artifact huấn luyện gốc không bị ghi đè. Nhóm vẫn phải tự kiểm tra biểu đồ, hoàn thiện nhận định/đặc trưng và giải thích giới hạn.

Notebook có 15/15 code cell thực thi; toàn suite 346 passed. PNG được kiểm tra metadata; không tuyên bố QA trực quan vì OS từ chối quyền đọc ảnh.

## Ghi nhận hỗ trợ AI — Bước 6D.4 (2026-12-06)

Codex tạo src/gradient_boosting_acceptance.py và 5 synthetic tests cho nghiệm thu chỉ đọc. Module kiểm tra 27 artifact, tính lại validation metrics từ prediction lưu, đối chiếu schema/alignment/errors/metrics/importance/tree/loss/staged results, xác minh notebook và student registers, tạo manifest, acceptance checks, test inventory, handoff và final report strict JSON. Không fit/predict mô hình nghiên cứu, không đọc target test. 200 staged rows được xác minh wide: 100 stage × train/validation, mỗi dòng có raw và clipped metrics; stage cuối khớp metric lưu.

Kết quả: 24 PASS, 0 FAIL, 3 PENDING; toàn suite 351 passed, 0 failed/skipped; 346 node ID cũ giữ nguyên, thêm 5. pip check sạch; 171 file duy nhất khớp SHA-256. Metadata 11 PNG đạt; visual QA PENDING do OS từ chối quyền xem. Technical status/handoff PENDING, academic_acceptance=false. Nhóm phải tự xem ảnh, hoàn thiện 16 nhận định, rà soát 20 quyết định đặc trưng và giải thích mã/kết quả.


## Ghi nh?n h? tr? AI ? B??c 6E (2026-12-06)

Codex h? tr? t?ch h?p `src/model_comparison.py` theo h??ng ch? ??c artifact ?? l?u, ki?m tra c?n ch?nh timestamp/actual, t?nh l?i validation metrics, l?p b?ng so s?nh, report/handoff, 11 bi?u ?? v? c?p nh?t Notebook 05. Codex b? sung 14 synthetic tests cho c?n ch?nh, metrics, th? h?ng, m?c ti?u, grouped importance, b?o to?n nh?n ??nh sinh vi?n, kh?ng g?i fit/predict v? schema 15 prompt. C?c gi? tr? hu?n luy?n kh?ng ???c t?i t?o trong l??t n?y.

To?n b? 11 h?nh ?? ???c m? xem tr?c ti?p sau khi xu?t; nh?n, ch? gi?i v? ch?n trang hi?n th? r?. Notebook d?ng artifact ?? l?u v? ???c ch?y b?ng kernel c?a `.venv`, 18/18 code cell ho?n t?t. Vi?c n?y kh?ng ph?i nghi?m thu h?c thu?t: nh?m v?n c?n t? ki?m ch?ng ngu?n, quy?t ??nh ??c tr?ng, ho?n thi?n nh?n ??nh v? gi?i th?ch k?t qu?. Kh?ng ??nh gi? test, kh?ng CV/tuning/feature selection; `academic_acceptance=false`.


### Ki?m ch?ng cu?i B??c 6E

Sau thay ??i cu?i, to?n suite ??t 365 passed, 0 failed, 0 skipped; 14 pytest item m?i, 351 node ID c? ???c gi? nguy?n. `pip check` tr? v? ?No broken requirements found.? Manifest c? 22 artifact d? li?u v? h?nh; m?i SHA-256, k?ch th??c, schema CSV v? s? d?ng ??u kh?p. 11 bi?u ?? PNG ???c m? xem, metadata 300 DPI ??t. Notebook 05 ch?y 18/18 code cell kh?ng l?i; source c?a 38 cell c? kh?p snapshot. ??i chi?u 206 protected entries: kh?ng thi?u file; Notebook l? thay ??i ???c ph?p, 205 m?c kh?c kh?ng ??i. Kernel c? c?nh b?o IPython history ch? ??c; kh?ng ?nh h??ng cell execution.


| 2026-12-07 | Codex | Hỗ trợ kỹ thuật Bước 7A: rà soát leakage/provenance, thiết kế timestamp-only expanding folds, tạo artifact contract/summary/checks/figures và Notebook 06, viết kiểm thử synthetic | `src/temporal_cv.py`, `tests/test_temporal_cv.py`, `outputs/cross_validation/`, `notebooks/06_cross_validation_and_tuning.ipynb`, tài liệu Bước 7A | Kiểm tra nguồn từ schema/EDA/Feature Engineering; test synthetic; chạy module chỉ đọc timestamp outer-train. 19/19 test module và 384/384 toàn suite passed; 365 node ID cũ giữ nguyên, pip check sạch, Notebook 06 chạy 5/5 cell, 206/206 hash khớp. Nhóm cần xác nhận gap, rà soát schema đề xuất, hoàn thiện nhận định và giải thích thiết kế; chưa chạy CV mô hình và chưa nghiệm thu học thuật | Chưa xác nhận |

| 2026-12-07 | Codex | Hỗ trợ kỹ thuật Bước 7A.1: đối chiếu policy nhóm xác nhận, xác minh fingerprint/folds/schema từ artifact timestamp-only, tạo schema/contract/handoff/checks xác nhận, viết validator và synthetic tests | `src/temporal_cv_confirmation.py`, `tests/test_temporal_cv_confirmation.py`, năm hồ sơ mới trong `outputs/cross_validation/`, `outputs/verification/temporal_cv_7a1_test_inventory.json`, snapshot SHA-256 7A.1 và tài liệu tiến độ | Không đọc target test; không chạy CV, fit/predict hoặc tính metric nghiên cứu. Module nghiệm thu 7A.1 ghi 13 PASS/6 PENDING; 16 pytest items mới; toàn suite 402 passed, 0 failed/skipped; 384 node ID cũ giữ nguyên; pip check sạch. Nhóm xác nhận schema 18, gap=0 theo giả định label availability và origin 00:00 mỗi ngày. Baseline CV sẵn sàng kỹ thuật, nhưng CV mô hình vận hành chờ nguồn weather forecast/scenario. `academic_acceptance=false` | Chưa xác nhận |

## H? tr? AI ? B??c 7B (2026-12-07)

Codex h? tr? ki?m tra contract/membership, t?ch h?p module `src/baseline_cv.py`, t?o synthetic tests, ch?y baseline temporal CV theo c?u h?nh nh?m ?? x?c nh?n, ki?m tra v? xu?t metrics/OOF/profile/diagnostics/figures, b? sung Notebook 06 v? c?p nh?t t?i li?u. L?n th?c thi th?nh c?ng c? 15 fit operations; execution log c?ng gi? l?i l?n d?ng tr??c fit v? l?n l?i sau 15 fit ?? kh?ng che khu?t ho?t ??ng th?c t?. Codex kh?ng vi?t nh?n ??nh sinh vi?n ho?c nghi?m thu h?c thu?t. Nh?m c?n ki?m ch?ng k?t qu?, gi?i th?ch m? ngu?n v? ho?n thi?n di?n gi?i. Kh?ng ch?y ML CV, test evaluation, tuning ho?c ch?n m? h?nh cu?i.

Ki?m tra ho?n t?t: 423/423 test passed; 21 pytest item m?i, kh?ng m?t node ID c?; notebook 06 ch?y 10/10 code cell tr?n `.venv`; `pip check` kh?ng l?i; 229/229 SHA-256 b?o v? kh?p. T?m h?nh ???c Codex r? b?ng contact sheet; nh?m v?n c?n t? xem v? ??nh gi? n?i dung khoa h?c.

## H? tr? AI ? B??c 7C.1 (2026-12-07)

Codex r? so?t confirmed contract v? API B??c 5/6/7B; tri?n khai c?c transformer/pipeline CV ri?ng, helper Linear Regression CV, synthetic readiness checks, test v? artifact k? thu?t; c?p nh?t t?i li?u v? ki?m tra b?o to?n. Kh?ng fit/predict d? li?u nghi?n c?u ho?c ch?y ML CV. Nh?m ch?u tr?ch nhi?m ??c, ki?m ch?ng, ch?nh s?a v? gi?i th?ch m?; nh?n ??nh/nghi?m thu h?c thu?t kh?ng do AI th?c hi?n.

### H? tr? AI ? B??c 7C.1 (2026-12-07, ki?m tra cu?i)

Codex tri?n khai module CV ri?ng cho feature engineering, preprocessing v? Linear Regression pipeline; t?o h? s? synthetic, readiness, ki?m th? v? c?p nh?t t?i li?u. Ki?m tra cu?i: 34 pytest item m?i v? 457/457 to?n suite passed; 423 node ID c? ???c b?o to?n, kh?ng c? node ID b? x?a; `pip check` s?ch; 312/312 SHA-256 kh?p. Ch? fixture synthetic ???c fit/predict. Nh?m v?n c?n t? ki?m ch?ng, ch?nh s?a v? gi?i th?ch m?; ch?a ch?y ML CV nghi?n c?u v? ch?a nghi?m thu h?c thu?t.

### H? tr? AI ? B??c 7C.2 (2026-12-07)

Codex ti?n ki?m fingerprint/contract, t?o orchestration cho CV, ch?y n?m fold train-only, t?nh metrics v? ??i chi?u baseline, t?o artifacts, test v? t?i li?u. L?n ch?y ??u d?ng ? diagnostics sau m?t fit/predict v? truy?n raw inputs v?o ColumnTransformer; log gi? l?i, s?a lu?ng transform ?? d?ng fitted Feature Engineering r?i l?n ch?y k? ti?p ho?n th?nh. Log ghi 6 fit/6 predict t?ch l?y qua hai attempt; b?o c?o cu?i ch? t?ng h?p attempt th?nh c?ng 5 fit/5 predict. 14 test m?i v? 471/471 to?n suite passed; 457 node ID c? gi? nguy?n; pip check s?ch; 387/387 file c? kh?p SHA-256. Kh?ng d?ng outer validation/test, kh?ng tuning. Nh?m v?n ph?i t? ki?m ch?ng v? gi?i th?ch k?t qu?; AI kh?ng l?m nghi?m thu h?c thu?t.

### Hỗ trợ AI — Bước 7C.3

Codex kiểm tra handoff và checksum 7C.2, triển khai reporting chỉ đọc artifact, tính lại metric từ OOF đã lưu, tạo bảng/biểu đồ và tích hợp phần đọc artifact vào Notebook 06. Bổ sung 6 test reporting; toàn suite đạt 477 passed, 0 failed/skipped (471 node ID cũ được giữ, thêm 6), `pip check` sạch. Notebook chạy 17/17 code cell; 24 cell nguồn cũ được giữ nguyên. Đã trực tiếp xem 12 biểu đồ; sau khi sửa nhãn chồng và chú giải lặp, kiểm tra trực quan đạt. Không fit, predict hoặc đọc dữ liệu nghiên cứu mới, outer validation hay test. Nhóm vẫn cần tự kiểm chứng và viết nhận định học thuật; `academic_acceptance=false`.

Bước 7C.3 SHA-256: 403/404 file bảo vệ khớp; Notebook 06 là thay đổi duy nhất trong phạm vi, các source cell cũ được bảo toàn; không có file thiếu hoặc thay đổi ngoài phạm vi.

### Hỗ trợ AI — Bước 7C.4 (2026-12-07)

Codex xây dựng module nghiệm thu chỉ đọc, kiểm tra inventory/hash của artifact 7C.2–7C.3, tính lại metrics từ OOF đã lưu, xác minh fold/baseline/prediction/coefficient/reporting/notebook evidence, tạo manifest, acceptance checks, final report và handoff kỹ thuật. Không fit, predict, refit, chạy lại CV, thay đổi Notebook 06 hoặc đánh giá outer validation/test. Đã thêm 7 test nghiệm thu; toàn suite 484 passed, 0 failed/skipped, 477 node ID cũ được giữ; `pip check` sạch. Kết quả kỹ thuật không thay thế việc nhóm sinh viên tự kiểm chứng và giải thích; các nhận định học thuật, giả định label availability, khả năng weather forecast vận hành và lựa chọn cuối vẫn thuộc nhóm. `academic_acceptance=false`.
# Ghi nhận hỗ trợ AI — Bước 7D.1 (2026-12-07)

Codex hỗ trợ tích hợp kỹ thuật module `src/random_forest_cv.py`, tạo synthetic tests, kiểm tra artifact/hợp đồng CV đã lưu, tạo configuration/tuning proposal và handoff, cập nhật tài liệu, chạy kiểm thử và đối chiếu checksum. Hai lỗi trong synthetic verification (so sánh clone estimator, nhận diện passthrough của scikit-learn và giá trị ví dụ scorer) được sửa dựa trên kết quả chạy thực tế. Không có dataset nghiên cứu nào được fit/predict; không chạy CV, tuning hoặc đánh giá test. Nhóm chịu trách nhiệm kiểm chứng mã nguồn, xác nhận tuning plan riêng và viết nhận định học thuật; `academic_acceptance=false`.

Kết quả xác minh kỹ thuật: 32 synthetic checks PASS, 11 test mới PASS, 495 test toàn dự án PASS; 484 node ID cũ được giữ, không có node bị xóa. `pip check` sạch, 438/438 SHA-256 khớp. Các lỗi tích hợp synthetic và fixture test đã được sửa; không có kết quả nghiên cứu phát sinh từ các lần kiểm tra đó.

### H? tr? AI ? B??c 7D.2 (2026-12-07)

Codex h? tr? ti?n ki?m handoff/fingerprint/fold membership, ho?n thi?n orchestration d?ng `src/random_forest_cv.py`, th?m synthetic tests, ch?y ??ng reference CV 5 fold theo y?u c?u c?a nh?m, ki?m tra OOF/baseline/Linear Regression alignment, metrics, preprocessing isolation, feature importance v? tree diagnostics; ??ng th?i t?o CSV/JSON handoff v? c?p nh?t t?i li?u. L??t ch?y nghi?n c?u th?nh c?ng ghi 5 fits v? 5 predicts; kh?ng tuning, kh?ng truy c?p target outer validation/test, kh?ng s?a readiness l?ch s?. Nh?m ph?i t? ki?m ch?ng, gi?i th?ch m? v? k?t qu?, ho?n thi?n di?n gi?i h?c thu?t v? ??nh gi? gi?i h?n weather/label availability. `academic_acceptance=false`, `operational_readiness=false`.

Ki?m tra cu?i 7D.2: 500/500 pytest passed, 0 failed/skipped; 5 item m?i, 495 node ID tr??c ?? ???c gi? nguy?n. `pip check` s?ch. Snapshot 454 protected paths: 449 hash kh?ng ??i, 5 thay ??i ch? l? t?i li?u ???c cho ph?p, 0 ???ng d?n thi?u/ngo?i ph?m vi. Chi ti?t: `outputs/verification/random_forest_cv_7d2_test_inventory.json` v? hai snapshot SHA-256 7D.2.

## H? tr? AI ? B??c 7D.3 Random Forest tuning (2026-12-07)

Codex t?ch h?p `src/random_forest_cv_tuning.py`, vi?t synthetic tests, x?c minh authorization/proposal/fingerprint/fold membership, tri?n khai tu?n t? 20?5 candidate-fold v?i checkpoint/resume, t?ng h?p metrics v? comparison, xu?t 15 CSV/6 JSON, ki?m tra artifact, c?p nh?t t?i li?u v? ch?y test suite. Nh?m ?? cung c?p tuning authorization, candidate budget, fold/schema/metric policy v? ti?u ch? x?p h?ng.

M?t attempt ??u b? l?i sau fit/predict khi tr?ch xu?t tree diagnostics v? `estimators_` l? list; fold ???c ch?y l?i sau khi ghi nh?n l?i. Hai l?i serialization/metric aggregation ? giai ?o?n t?ng h?p ???c s?a v? artifact d?ng l?i t? checkpoint, kh?ng ph?t sinh fit m?i. T?ng th?c t?: 100 candidate-fold fit/predict h?p l? c?ng m?t fit/predict attempt l?i; c?c l?n resume b?o c?o ch? ??c checkpoint. Kh?ng truy c?p outer validation ho?c test; kh?ng refit m? h?nh t?t nh?t; kh?ng ch?n m? h?nh cu?i. Nh?m ph?i t? ki?m ch?ng ph?p th?, gi?i th?ch selection bias, fold variation v? gi?i h?n weather quan s?t. `academic_acceptance=false`.

Ki?m th? cu?i: 17 test m?i passed; to?n suite 517 passed, 0 failed, 0 skipped; 500 node ID tr??c b??c ???c gi?. `pip check` s?ch; 46 artifact checks PASS; snapshot checksum b?o v? 478/478 file ngo?i ph?m vi kh?p tr??c khi c?p nh?t t?i li?u v? k?t qu? sau ???c ghi ri?ng.

## Bước 7D.4 — hỗ trợ reporting Random Forest Temporal CV

Codex hỗ trợ kỹ thuật xây dựng module reporting chỉ đọc artifact, tái tính metrics từ OOF đã lưu, tổng hợp candidate/fold/baseline/Linear Regression, phân tích residual/runtime/complexity, tạo biểu đồ, bổ sung Notebook 06, test và tài liệu. Trong tiền kiểm phát hiện timestamp OOF/checkpoint và trường ranh giới fold của tuning artifacts lưu sai dạng; metadata được khôi phục trong bộ nhớ bằng fold membership và fold metadata đã xác minh. Artifact gốc không bị sửa. Không fit/predict/research CV mới. Nhóm cần tự kiểm chứng kết quả, hoàn thiện observation register và giải thích lựa chọn/giới hạn; AI không đưa ra nghiệm thu học thuật.

## X?c minh k?t th?c B??c 7D.4

Run All Notebook 06 ?? th?c thi 23/23 code cell b?ng interpreter `.venv\Scripts\python.exe`, kh?ng c? error output; 36 cell ngu?n c? ???c gi? nguy?n. To?n suite pytest thu th?p v? passed 524/524, 0 failed, 0 skipped; 7 node ID m?i, gi? nguy?n to?n b? 517 node ID t? snapshot 7D.3. `pip check` kh?ng ph?t hi?n dependency l?i. SHA-256 tr?n 627 ???ng d?n b?o v?: 621 kh?ng ??i, 6 thay ??i n?m trong danh s?ch t?i li?u/Notebook ???c ph?p, 0 file thi?u v? 0 thay ??i ngo?i ph?m vi.

Bi?u ?? x?p h?ng ?ng vi?n ?? ???c m? xem l?i sau khi chuy?n legend ra ngo?i v?ng d? li?u; c?c h?nh c?n l?i ???c ki?m tra qua contact sheet. ??y l? x?c minh k? thu?t, kh?ng ph?i nghi?m thu h?c thu?t. `academic_acceptance=false`; ch?a d?ng outer validation/test, ch?a refit m? h?nh cu?i v? ch?a ch?y Gradient Boosting CV.

## H? tr? AI ? B??c 7D.5 (2026-12-07)
Codex h? tr? k? thu?t t?o module nghi?m thu ch? ??c, regression tests synthetic cho l?i timestamp, ki?m tra 100 checkpoint/105.020 OOF rows, t?nh l?i metrics t? artifact, l?p manifest/checks, ki?m tra bi?u ??/Notebook, ch?y pytest v? `pip check`, c?ng c?p nh?t b?o c?o/handoff. Nh?m cung c?p quy tr?nh, contract v? gi?i h?n; c?n t? ki?m ch?ng ngu?n, gi?i th?ch c?ch kh?i ph?c timestamp v? ho?n thi?n nh?n ??nh h?c thu?t. Kh?ng c? research fit/predict m?i, kh?ng d?ng outer validation/test; `academic_acceptance=false`.

## K?t qu? nghi?m thu k? thu?t 7D.5

?? x?c minh 86 artifact t?ng h?p (9 preparation, 18 reference, 21 tuning summary, 38 reporting) v? 186 file v?t l? t?nh c? 100 checkpoint. L?i timestamp b?t ngu?n t? `pd.Timestamp(int)` di?n gi?i positional `RangeIndex` th?nh nanosecond k? t? epoch; fold boundary c?ng t?ng l?u row position. Acceptance kh?i ph?c metadata ri?ng trong b? nh?/artifact acceptance qua `(fold_id, row_identifier)` ??i chi?u ch?nh x?c membership c? th? t?, sau ?? ??i chi?u actual v?i Reference. To?n b? 100 checkpoint v? 105.020 OOF rows (bao g?m 5.251 d?ng c?a `rf_cv_017`) kh?p row identity, actual, prediction v? sai s?; artifact ngu?n kh?ng b? s?a.

T?o acceptance manifest, checks, timestamp alignment audit, recovery report, final report v? handoff. 20 PNG ?? ???c xem qua contact sheet; 10 h?nh quan tr?ng c?ng ???c m? ri?ng. Notebook 06 kh?ng ??i n?n t?i s? d?ng b?ng ch?ng 23/23 code cells th?nh c?ng. Regression tests timestamp d?ng fixture synthetic. Full suite: 532 passed, 0 failed, 0 skipped; 8 item m?i, b?o to?n 524 node ID c?. `pip check` s?ch. Handoff ch? cho ph?p chu?n b? Gradient Boosting CV khi ki?m tra k? thu?t v? SHA ??t; kh?ng cho ph?p ch?y CV/tuning. `academic_acceptance=false`; kh?ng d?ng outer validation/test, kh?ng refit v? kh?ng fit/predict nghi?n c?u trong 7D.5.

C?c gi?i h?n c?n l?i: candidate selection tr?n c?ng CV folds c? selection bias; weather l? quan s?t l?ch s?; gap=0 ph? thu?c gi? ??nh label availability c?a nh?m; schema 18 ??c tr?ng ch?a ph?i feature selection cu?i; tuned feature importance kh?ng c? do kh?ng refit; ch?a c? nghi?m thu h?c thu?t ho?c operational readiness.

### Hỗ trợ AI — Bước 7E.1 (2026-12-07)

Codex hỗ trợ kiểm tra handoff/metadata, triển khai pipeline Gradient Boosting CV 18 đặc trưng, helper serialize timestamp/checkpoint, candidate proposal tất định, synthetic fit/predict, tests và tài liệu. Không nạp dữ liệu nghiên cứu để fit/predict, không chạy CV/tuning, không dùng outer validation/test. Hai fit và hai predict là synthetic only. Cờ thực thi nghiên cứu và tuning vẫn false; `academic_acceptance=false`. Nhóm cần tự kiểm chứng, chỉnh sửa/giải thích mã, phê duyệt proposal và hoàn thiện nhận định học thuật.

## H? tr? AI ? B??c 7E.2 (2026-12-07)

Codex h? tr? ki?m tra handoff v? artifact, tri?n khai orchestration Reference CV/checkpoint, so?n synthetic tests, ch?y ??ng m?t l??t 5-fold tr?n outer-train theo ph?m vi ng??i d?ng cho ph?p, ??i chi?u OOF v? metrics, c?p nh?t h? s?/t?i li?u, ch?y to?n suite v? `pip check`. M?t l?n g?i helper ban ??u b? t? ch?i tham s? tr??c estimator fit; m?t l?i hi?n th? CLI x?y ra sau khi artifact l??t ch?y ?? ???c ghi. C? hai ???c ghi nh?n; l?i sau ch? c?n s?a th?ng b?o v? comparison ???c t?i t?ng h?p t? OOF, kh?ng ch?y th?m fit/predict. Kh?ng tuning, kh?ng d?ng outer validation/test, kh?ng ch?n m? h?nh cu?i. Nh?m c?n t? ki?m ch?ng ngu?n, gi?i th?ch code/k?t qu? v? ho?n thi?n nh?n ??nh h?c thu?t; `academic_acceptance=false`.

### H? tr? AI ? B??c 7E.3 (2026-12-07)

Codex ??c contract/schema/fold/candidate artifacts, tri?n khai module tuning v? 6 synthetic tests, x?c minh 5 Reference checkpoint, th?c hi?n tuning ???c ng??i d?ng cho ph?p ??ng 30 candidate ? 5 fold, t?o 145 fit/predict m?i, checkpoint v? reporting artifacts. Codex ??i chi?u 157.530 OOF rows, t?nh l?i metrics, x?p h?ng v? c?p nh?t t?i li?u. M?t l?i aggregation sau fit do t?n c?t tham chi?u v? m?t `PermissionError` Windows trong l??t resume ch? ???c x? l? b?ng checkpoint reuse/report rebuild; kh?ng fit ho?c predict b? sung. To?n suite ??t 566 passed, 0 failed/skipped; `pip check` s?ch. Nh?m ph?i t? ki?m ch?ng m?/k?t qu?, gi?i th?ch quy tr?nh v? ho?n thi?n di?n gi?i h?c thu?t; kh?ng xem k?t qu? n?y l? nghi?m thu h?c thu?t ho?c l?a ch?n m? h?nh cu?i.
Protected SHA-256 ??i chi?u 760 ???ng d?n: 755 checksum kh?ng ??i, 5 t?p t?i li?u ???c ph?p c?p nh?t, kh?ng thi?u ho?c ??i ngo?i ph?m vi.


## B??c 7E.4 ? B?o c?o Gradient Boosting CV

B?o c?o ???c t?ng h?p t? OOF, checkpoint v? c?c h? s? ?? l?u ? 7E.2?7E.3; b??c n?y kh?ng fit ho?c predict l?i m? h?nh. K?t qu? c? 30 candidate, 157.530 OOF rows, 18 b?ng CSV ph?n t?ch, 2 CSV manifest v? 18 bi?u ?? PNG 300 DPI. `gb_cv_023` ??ng ??u theo mean-fold clipped MAE 47,476564 rides/hour; kho?ng c?ch t?i candidate th? hai l? 0,059758. ??y l? best searched candidate tr?n c?ng n?m fold, kh?ng ph?i m? h?nh cu?i. T?m ph??ng ph?p ???c ??i chi?u tr?n 5.251 quan s?t OOF.

Notebook 06 c? 54 cell (28 code cells), ch?y th?nh c?ng 28/28 b?ng project `.venv`; 48 cell ngu?n tr??c ?? ???c gi? nguy?n. Full suite: 571 passed, 0 failed, 0 skipped; 5 node ID m?i v? to?n b? 566 node ID c? ???c gi?. `pip check` s?ch. Chi ti?t ? `outputs/cross_validation/gradient_boosting/reporting/` v? snapshot trong `outputs/verification/gradient_boosting_cv_7e4_*`. Kh?ng d?ng outer validation/test; `academic_acceptance=false`.

### Hỗ trợ AI — Bước 7E.5 (2026-12-07)
Codex hỗ trợ tạo module acceptance chỉ đọc, synthetic regression tests, kiểm tra checkpoint/OOF/timestamp/metrics/ranking/biểu đồ/Notebook evidence, tạo hồ sơ và cập nhật tài liệu. Trong quá trình kiểm tra, acceptance phát hiện report nguồn 7E.4 gán nhầm 300 metric rows thành 300 logical evaluations (đúng theo execution log là 150). Report nguồn được giữ nguyên; handoff 7F readiness=false. Không có research fit/predict, không chạy lại CV/tuning/Notebook và không dùng outer validation/test. Nhóm cần tự kiểm chứng mã nguồn và hoàn thiện nhận định học thuật; academic acceptance=false.


### Ghi nh?n h? tr? AI ? B??c 7E.5.1 (2026-12-07)

Codex truy nguy?n v? s?a l?i `logical_evaluations` trong reporting Gradient Boosting CV, b? sung ki?m tra candidate-fold/metric variant/execution coverage v? regression tests, refresh ri?ng metadata, ch?y nghi?m thu l?i c?ng full pytest v? pip check, l?p correction provenance/checksum v? c?p nh?t t?i li?u. Gi? tr? ???c t?nh t? proposal, confirmed folds, metrics v? log ?? l?u: 150 logical evaluations; 150 raw + 150 clipped metric rows; 145 fit/predict nghi?n c?u l?ch s?; 5 Reference reuse. Kh?ng ph?t sinh research fit/predict, CV, tuning, plot generation ho?c notebook execution. T?p `.tmp` ???c gi? l?i; 91 c?p c?a log d? ?? ???c ??i chi?u v?i log ho?n ch?nh, c?n li?n k?t ch?nh x?c t?i attempt PermissionError ?? PENDING. Nh?m c?n t? ki?m tra m? v? h? s?, ??ng g?p ch?nh s?a, gi?i th?ch k?t qu? v? ho?n thi?n nh?n ??nh/academic acceptance; Codex kh?ng nghi?m thu h?c thu?t thay nh?m.


## H? tr? AI t?i B??c 7F.1

Codex h? tr? ki?m tra handoff v? artifact CV ?? l?u, t?ng h?p registry/metrics, x?y module chu?n b?, synthetic regression tests, selection protocol, evaluation/test-protection contracts v? t?i li?u. B??c n?y kh?ng n?p d? li?u nghi?n c?u, kh?ng fit/predict, kh?ng ??nh gi? outer validation/test, kh?ng ch?y l?i CV/tuning v? kh?ng ch?n m? h?nh cu?i. Nh?m c?n ki?m ch?ng, hi?u/gi?i th?ch m? v? t? x?c nh?n eligibility, policy, nh?n ??nh v? nghi?m thu h?c thu?t; `academic_acceptance=false`.

Ki?m ch?ng k? thu?t 7F.1: 610 pytest passed; 15 item m?i, 595 node ID c? ???c b?o to?n; pip check s?ch. Preparation c? 8 PASS, 0 FAIL, 3 PENDING cho quy?t ??nh c?a nh?m. Protected SHA: 998/1002 file ngu?n kh?ng ??i, b?n c?p nh?t t?i li?u n?m trong ph?m vi cho ph?p.

## H? tr? AI ? B??c 7F.2 (2026-12-07)

Codex h? tr? ??c handoff v? API, tri?n khai module chu?n b? pipeline outer validation d?ng factory ?? c?, guard kh?a th?c thi nghi?n c?u, checkpoint synthetic, helper ki?m tra success/tie policy ch? cho fixture synthetic, regression tests v? t?i li?u. T?m ph??ng ph?p ch? ???c fit/predict tr?n fixture synthetic nh?; kh?ng n?p d? li?u nghi?n c?u, kh?ng ??c target outer validation/test, kh?ng ch?y CV/tuning ho?c ch?n m? h?nh. Test resume ?? ph?t hi?n v? s?a sai kh?c t?n kh?a gi?a checkpoint (`candidate_id`) v? reporting (`method_id`). Nh?m c?n t? ki?m ch?ng, hi?u v? gi?i th?ch m? ngu?n c?ng nh? t? x?c nh?n policy/eligibility v? nh?n ??nh h?c thu?t. `academic_acceptance=false`.


## H? tr? AI ? B??c 7F.3 v? 7F.3.1

Codex ki?m tra artifact/handoff, t?ch h?p runner outer validation, s?a validator configuration status v? l?i diagnostics ??c `day_period` t? raw thay v? engineered features, b? sung synthetic regression test, t?o authorization supplement theo y?u c?u ng??i d?ng, ti?p t?c t? baseline checkpoints, ki?m tra metrics/checkpoints, t?o b?o c?o v? c?p nh?t t?i li?u. L??t nghi?n c?u b? l?i v? retry ???c gi? nguy?n trong execution log; kh?ng che gi?u l?ch s?. Th?c nghi?m ?? d?ng 9 fit/9 predict cho 8 logical evaluations, kh?ng ??c target test. Nh?m c?n t? ki?m ch?ng, hi?u v? gi?i th?ch m? ngu?n, quy ??c l?a ch?n v? k?t qu?; kh?ng c? nghi?m thu h?c thu?t ho?c l?a ch?n m? h?nh cu?i do AI th?c hi?n.


## H? tr? AI ? B??c 7F.4

Codex h? tr? t?ch h?p m? reporting ch? ??c artifact, ?p d?ng selection policy do nh?m x?c nh?n, ki?m tra alignment/checkpoint/metrics, t?o synthetic regression tests, bi?u ??, t?i li?u v? c?p nh?t Notebook 06. Kh?ng c? research fit/predict m?i, kh?ng ch?y tuning/CV, kh?ng truy c?p test target v? kh?ng refit. Nh?m c?n t? ki?m ch?ng ngu?n artifact, ??c/gi?i th?ch m? v? k?t qu?, ho?n thi?n nh?n ??nh h?c thu?t; tr?ng th?i academic acceptance gi? false.


## H? tr? AI ? B??c 7F.5 (2026-12-08)

Codex tri?n khai module nghi?m thu artifact-only, synthetic regression tests, ??i chi?u checkpoint/prediction identity, t?nh l?i metric t? prediction ?? l?u, ?p d?ng l?i selection policy, ki?m tra configuration lock, CV provenance, SHA reconciliation, figures v? notebook evidence; t?o b?o c?o/handoff v? c?p nh?t t?i li?u. Kh?ng n?p dataset, kh?ng ??c target test, kh?ng fit/predict, refit, ch?y CV ho?c tuning. Nghi?m thu k? thu?t kh?ng thay nghi?m thu h?c thu?t; nh?m ph?i t? ki?m ch?ng, gi?i th?ch v? ho?n thi?n nh?n ??nh. `academic_acceptance=false`.


Ki?m tra cu?i: full suite 688 passed, 0 failed, 0 skipped; 25 pytest item m?i, gi? nguy?n ?? 663 node ID tr??c 7F.5. `pip check`: No broken requirements found. Snapshot SHA-256: 1.126 ???ng d?n c?; 1.122 kh?ng ??i, 4 thay ??i t?i li?u trong ph?m vi cho ph?p, 0 thi?u, 0 thay ??i ngo?i ph?m vi. Kh?ng ph?t sinh research fit/predict.

## Hỗ trợ AI ở Bước 7G.1

Codex kiểm tra read-only handoff, configuration lock, split/schema metadata, checksum và hồ sơ provenance; triển khai module chuẩn bị protocol metadata-only, synthetic regression tests, artifact proposals và tài liệu. Codex không nạp/parse target Test, không fit/predict nghiên cứu, không refit, không tạo fitted model, không chạy CV/tuning và không cấp quyền thực thi. Các proposal phải được nhóm kiểm chứng, xác nhận và giải thích; nhận định học thuật chưa được thực hiện bởi AI, `academic_acceptance=false`.

Kiểm chứng tự động 7G.1: 38 synthetic regression tests và 726 test toàn dự án passed; 688 node ID cũ được giữ nguyên. Nhóm vẫn cần tự rà soát protocol, quyết định đang PENDING và giải thích mã nguồn trước khi dùng ở bước sau.

## Hỗ trợ AI ở Bước 7G.2

AI hỗ trợ triển khai các helper pipeline, cách ly authorization, lưu model/checkpoint synthetic, timestamp và row identity validation, synthetic fixture/end-to-end checks, báo cáo kỹ thuật và cập nhật tài liệu. Toàn bộ fit/predict/evaluation trong bước này chỉ dùng dữ liệu synthetic; không truy cập target nghiên cứu, không refit mô hình cuối và không đánh giá Test thật. Nhóm cần đọc, kiểm chứng và giải thích pipeline, registry, giới hạn synthetic và các quyết định còn chờ xác nhận trước khi cấp phép nghiên cứu.
Kiểm chứng 7G.2: 23 pytest items mới, full suite 749 passed; 726 node ID trước bước được bảo toàn. Synthetic checks: 10 PASS, 0 FAIL, 0 PENDING. `pip check` sạch. Mọi số liệu và giới hạn được ghi trong final preparation report; không có research fit/predict hoặc truy cập target nghiên cứu.
## Hỗ trợ AI ở Bước 7G.3

Codex hỗ trợ triển khai runner refit có kiểm soát, ghi protocol/authorization theo yêu cầu hiện tại, dùng phạm vi Development và bốn fit được cấp phép (ba baseline, một Random Forest Reference). Codex bổ sung synthetic regression tests, xác minh checkpoint/model persistence và cập nhật báo cáo/manifest metadata. Thực thi thực tế có 4 research fit, 0 research predict, 0 retry; không nạp Test rows, không đọc Test target, không tạo Test metrics. Nhóm cần tự đọc, kiểm chứng và giải thích mã nguồn, cấu hình, artifact và giới hạn; `academic_acceptance=false`.

Kiểm chứng cuối 7G.3: 13 synthetic test items mới; toàn suite 762 passed, 0 failed/skipped, giữ nguyên 749 node ID cũ. `pip check` sạch. Bằng chứng SHA-256 cho 1.177 đường dẫn: 1.174 không đổi, 3 thay đổi được phép, không có file thiếu hay sửa ngoài phạm vi. Không phát sinh thêm research fit/predict trong các bước kiểm chứng sau refit.

## H? tr? AI ? B??c 7G.4
Codex h? tr? ki?m tra handoff v? authorization, tri?n khai ki?m so?t freeze prediction tr??c khi m? Test target, ghi prediction checkpoints, ??i chi?u identity/timestamp, t?nh metrics raw/clipped v? b? sung synthetic regression tests. Th?c thi nghi?n c?u c? 0 fit v? 4 predict theo ph?m vi ng??i d?ng cho ph?p. Nh?m c?n t? ??c, x?c minh v? gi?i th?ch m? ngu?n, protocol, k?t qu? v? gi?i h?n; t? vi?t nh?n ??nh h?c thu?t. `academic_acceptance=false`.
## Hỗ trợ AI ở Bước 7G.5

Codex triển khai reporting chỉ đọc artifact, tính lại metric từ actual/prediction đã lưu, tạo bảng mô tả và biểu đồ, thêm synthetic regression tests, cập nhật Notebook 07 và hồ sơ checksum/handoff. Trong reporting không có research fit/predict, không nạp model, không parse lại dataset nguồn, không đọc lại target Test, không chạy CV/tuning. Notebook được chạy bằng `.venv` và chỉ đọc artifact báo cáo. Nhóm sinh viên cần tự kiểm tra kết quả, giải thích cách tính và hoàn thiện nhận định học thuật; `academic_acceptance=false` và `operational_readiness=false`.

## H? tr? AI ? B??c 7G.6

Codex ?? h? tr? t?o module nghi?m thu ch? ??c, regression tests synthetic, ??i chi?u artifact/metric/checksum, m? t?ng PNG ?? ki?m tra tr?c quan, t?o acceptance report/handoff v? c?p nh?t t?i li?u. Trong b??c n?y kh?ng ??c l?i dataset ngu?n, kh?ng n?p model ?? fit, kh?ng g?i research fit/predict, kh?ng ch?y l?i notebook v? kh?ng th?c hi?n ph?n t?ch B??c 8. Nh?m sinh vi?n c?n ki?m ch?ng k?t qu?, t? ho?n thi?n nh?n ??nh h?c thu?t, ??ng g?p/ch?nh s?a m? ngu?n v? gi?i th?ch ???c quy tr?nh. Academic acceptance v? operational readiness v?n false.

## H? tr? AI ? B??c 8A
Codex ki?m tra handoff/configuration lock v? metric metadata, ??i chi?u ?? ch?nh x?c hi?n th? R?, t?o protocol module, synthetic tests, registries/contracts, t?i li?u v? handoff review 8B. B??c n?y kh?ng parse dataset, kh?ng ??c c?c h?ng actual/prediction Test, kh?ng fit/predict, kh?ng ph?n t?ch residual th?t, kh?ng t?o visualization th?c t? v? kh?ng n?p model. Nh?m ph?i ki?m ch?ng, ch?nh s?a, gi?i th?ch m? v? t? vi?t nh?n ??nh h?c thu?t; c?c ?? xu?t metric/group/access v?n ch? nh?m x?c nh?n. `academic_acceptance=false`.
Ki?m tra cu?i 8A: 16 synthetic tests m?i, full suite 827 passed, 0 failed/skipped; gi? nguy?n 811 node ID c?. `pip check` s?ch; 28 preparation checks PASS. SHA-256 bao ph? 1.535 file ??u v?o: 1.531 kh?ng ??i, 3 t?i li?u ???c s?a trong ph?m vi, 21 ???ng d?n m?i ???c t?o, kh?ng c? thay ??i ngo?i ph?m vi ho?c file thi?u.

## H? tr? AI ? B??c 8B

Codex tri?n khai pipeline ph?n t?ch ch? ??c c?c canonical actual/frozen prediction artifacts ?? l?u; t?o b?ng residual, metric m? r?ng, paired comparisons, bi?u ??, Notebook 08, synthetic regression tests, ki?m tra integrity v? h? s? handoff. Ng??i d?ng x?c nh?n protocol v? gi?i h?n truy c?p ch? trong artifact ?? l?u. B??c n?y kh?ng parse dataset ngu?n, kh?ng load model, kh?ng research fit/predict/refit/tuning v? kh?ng m? l?i l?a ch?n m? h?nh. Nh?m c?n t? ki?m ch?ng, ch?nh s?a/??ng g?p m? ngu?n, ho?n thi?n di?n gi?i h?c thu?t v? gi?i th?ch k?t qu?. `academic_acceptance=false`; `operational_readiness=false`.

## Hỗ trợ AI tại Bước 8C

Codex hỗ trợ xây module grouped error analysis, kiểm soát metadata-only authorization, tạo bảng/biểu đồ và mở rộng Notebook 08 chỉ đọc artifact, bổ sung synthetic regression tests, kiểm tra integrity và ghi tài liệu. Metadata nguồn chỉ được truy cập sau xác nhận rõ của nhóm, theo allowlist 13 cột và đúng 3.464 Test identities; target columns không được đọc. Không có research fit/predict, refit, tuning hoặc đánh giá mô hình mới. Nhóm cần tự kiểm chứng nguồn, giải thích code/kết quả, hoàn thiện student observations và nhận định học thuật; `academic_acceptance=false`.


## Hỗ trợ AI — Bước 8D

Codex hỗ trợ tích hợp module tổng hợp Feature Importance từ diagnostics đã lưu, synthetic regression tests, bảng/hình báo cáo, Notebook 08 và kiểm tra provenance. Không truy cập dataset, không nạp mô hình, không fit/predict, không chạy permutation importance/SHAP/PDP/ICE. Nhóm cần tự kiểm chứng mã, đọc bằng chứng và hoàn thiện diễn giải học thuật; các trường student interpretation/reviewer để trống. Chi tiết tại `docs/model_interpretation.md`.

## H? tr? AI ? B??c 8E

Codex h? tr? t?ch h?p module ch? ??c saved reports, t?o evidence/limitation/application/roadmap registers, m? r?ng Notebook 08, synthetic regression tests v? ki?m tra provenance. Kh?ng truy c?p dataset, kh?ng n?p m? h?nh, kh?ng fit/predict, kh?ng tuning v? kh?ng thay ??i k?t qu? Test. Nh?m sinh vi?n ph?i t? ki?m ch?ng ngu?n, gi?i th?ch c?c tr?ng th?i m?c ti?u, vi?t nh?n ??nh h?c thu?t v? r? so?t kh? n?ng ?p d?ng; student interpretation/reviewer fields ?? tr?ng. Academic acceptance v? operational readiness ti?p t?c false.

B??c 8E ho?n t?t h? tr? k? thu?t b?ng saved-artifact synthesis, Notebook 08 v? synthetic regression tests. Full pytest 897 passed (881 node ID c? gi?, 16 m?i), `pip check` s?ch; 43 acceptance checks PASS, 0 FAIL, 3 PENDING kh?ng ch?n. SHA ch? c? 4 thay ??i t?i li?u/notebook ???c ph?p; 0 research fit/predict, model load ho?c dataset access. C?c tr??ng di?n gi?i c?a sinh vi?n ?? tr?ng; nh?m t? vi?t nh?n ??nh h?c thu?t. `academic_acceptance=false`, `operational_readiness=false`.

## H? tr? AI ? B??c 8F

Codex h? tr? x?y d?ng acceptance module ch? ??c saved artifacts, synthetic regression tests v? t?ng h?p h? s? nghi?m thu 8A?8E. Kh?ng n?p model, kh?ng truy c?p dataset, kh?ng ch?y fit/predict ho?c ph?n t?ch l?i. Nh?m c?n t? ki?m tra t?ng b?ng ch?ng, ho?n thi?n academic review checklist v? vi?t di?n gi?i h?c thu?t. Handoff B??c 9 kh?ng c?p quy?n ch?y demo ho?c d? b?o; academic acceptance v? operational readiness ti?p t?c false.

B??c 8F: ki?m tra 8A?8E b?ng saved artifacts; 31 acceptance checks PASS, 0 FAIL, 3 provenance PENDING kh?ng ch?n. Full pytest 928 passed, gi? 897 node ID c?, th?m 31; pip check s?ch. Trong 1.723 protected paths, 1.720 kh?ng ??i, ba t?i li?u ???c ph?p c?p nh?t, kh?ng c? thay ??i ngo?i ph?m vi ho?c file thi?u. Kh?ng c? research fit/predict/model deserialization/dataset access trong 8F. Handoff B??c 9 ch? chuy?n metadata; nh?m t? ho?n thi?n review h?c thu?t; academic acceptance v? operational readiness v?n false.


## H? tr? AI ? B??c 9A

Codex h? tr? ki?m tra handoff v? metadata model, hash bytes artifact m? kh?ng deserialize, l?p requirements/traceability, ki?n tr?c, UI/page registry, input/output/model-service/authorization contracts, synthetic tests, t?i li?u v? handoff 9B. Kh?ng ??c dataset, kh?ng load model, kh?ng fit/predict, kh?ng g?i API v? kh?ng tri?n khai Streamlit. Nh?m c?n t? review to?n b? decision register; hai contract discrepancy PENDING ph?i ???c gi?i quy?t tr??c khi service ???c x?y d?ng. `academic_acceptance=false`, `operational_readiness=false`.


### X?c minh cu?i B??c 9A

Synthetic regression tests: 9/9 passed; full suite: 937 passed, 0 failed, 0 skipped; b?o to?n 928 node ID c? v? th?m 9. `pip check` s?ch. SHA-256 b?o v? 1.768 file hi?n h?u: 1.765 kh?ng ??i, 3 c?p nh?t t?i li?u ???c ph?p, 0 thay ??i ngo?i ph?m vi, 0 file thi?u v? 26 ???ng d?n m?i. Model artifact ch? ???c hash bytes, kh?ng deserialize; dataset kh?ng ???c truy c?p. Acceptance: 15 PASS, 0 FAIL, 2 PENDING kh?ng ch?n vi?c chu?n b?; hai PENDING ph?i x? l? tr??c khi tri?n khai service ? 9B.


## Hỗ trợ AI ở Bước 9A.1

Codex đối chiếu saved metadata cho model lock, raw/engineered schemas, preprocessing và handoff 8F; triển khai reconciliation module, 18 synthetic regression tests, canonical supplemental input contract, checks, report, manifest, handoff versioned và tài liệu. Historical input contract, Step 8F handoff, model lock, metrics và research artifacts được giữ nguyên. Model chỉ được hash bytes để kiểm tra checksum; không deserialize. Dataset không được truy cập; research fit/predict bằng 0. Full suite đạt 955 passed, giữ nguyên 937 node ID cũ; `pip check` sạch. SHA protection không có thay đổi ngoài phạm vi. Nhóm cần xem xét các quyết định UI/calendar/weather/scenario/export trong decision register; student decisions không được tự điền. Model loading/prediction chưa được cấp quyền; academic acceptance và operational readiness false.
# Hỗ trợ AI — Bước 9B.1

AI hỗ trợ triển khai service ứng dụng, validator, guard phân quyền, artifact verification, synthetic tests và tài liệu. Nhóm cần đọc, kiểm tra và giải thích các module; các synthetic kết quả không phải kết quả nghiên cứu. Không có fitted model nào được deserialize, không có dự đoán/huấn luyện nghiên cứu và không truy cập dataset. Academic acceptance chưa được đưa ra.


## H? tr? AI ? B??c 9B.2
AI h? tr? ki?m tra quy?n DEC12 d?ng m?t l?n, tri?n khai guard ti?u th? quy?n tr??c deserialize, x?c minh bytes v? ??c c?u tr?c runtime ?? fitted. Nh?m c?n t? ki?m tra v? gi?i th?ch provenance, c?u h?nh v? diagnostics. Ch? m?t model load th?c t?; kh?ng c? prediction, transform, fit nghi?n c?u ho?c dataset access. DEC13 ch?a ???c c?p; academic acceptance v? operational readiness v?n false.


## H? tr? AI ? B??c 9B.3
AI h? tr? b? sung authorization guard c? quota m?t l?n n?p/hai l??t predict, ch?y demo tr?n fixtures t?ng h?p, ki?m tra output/CSV, t?o summary/bi?u ??, regression tests v? h? s? nghi?m thu. Nh?m c?n t? xem fixtures, gi?i th?ch gi? ??nh, provenance, code v? k?t qu?. Kh?ng c? ground truth; kh?ng t?nh accuracy metrics. Kh?ng truy c?p dataset, fit nghi?n c?u hay g?i API. Academic acceptance v? operational readiness v?n false.

## H? tr? AI ? B??c 9C

AI h? tr? x?y d?ng v? Streamlit g?m ??nh tuy?n b?y trang, component giao di?n d?ng l?i, c?u h?nh theme, synthetic/UI tests v? h? s? verification. Nh?m c?n t? xem l?i c?u tr?c trang, x?c minh giao di?n trong tr?nh duy?t, hi?u c?c placeholder v? t? ho?n thi?n n?i dung h?c thu?t. B??c n?y kh?ng truy c?p dataset, kh?ng n?p m? h?nh, kh?ng d? ?o?n, kh?ng hu?n luy?n v? kh?ng g?i API. Academic acceptance v? operational readiness v?n false.

Ki?m ch?ng 9C: full pytest 1.007 passed, 0 failed, 0 skipped; b?o to?n 991 node ID c? v? th?m 16 test. `pip check` s?ch. UI ???c xem tr?c ti?p qua browser nh?ng screenshot kh?ng ???c l?u v?o workspace; responsive matrix c?n PENDING. Handoff ch? chu?n b? t?ch h?p ? b??c sau, kh?ng m? model/data/prediction authorization.


## H? tr? AI ? B??c 9D.1

AI h? tr? t?o Dashboard service ch? ??c, contract allowlist ghim checksum, UI summary/bi?u ??, synthetic regression tests v? h? s? verification. Nh?m c?n ki?m tra provenance t?ng ngu?n, x?c nh?n c?ch tr?nh b?y Final Test v? demo, ??c code/tests v? t? ho?n thi?n di?n gi?i h?c thu?t. Kh?ng truy c?p dataset, kh?ng n?p model, kh?ng predict/fit/refit, kh?ng g?i API v? kh?ng t?nh l?i metrics. Academic acceptance v? operational readiness v?n false.
## Hỗ trợ AI — Bước 9D.2

AI hỗ trợ triển khai Dataset Service chỉ đọc, checksum-pinned summary allowlist, Dataset page, bộ lọc dictionary/thống kê, synthetic security tests, tài liệu và hồ sơ kiểm tra. Nhóm cần đối chiếu từng nguồn summary, kiểm tra phân biệt full-dataset và train-only scope, hiểu cách tách schema lịch sử/cuối, và tự hoàn thiện diễn giải học thuật. Bước này không đọc hoặc băm dataset, không đọc row-level targets, không chạy fit/predict/refit/transform, không nạp model và không gọi API. `academic_acceptance=false`; `operational_readiness=false`.

Kiểm chứng 9D.2: 15 regression tests mới và full suite 1.032 passed; bảo toàn 1.017 node ID cũ; `pip check` sạch. Browser QA phát hiện và dẫn đến chỉnh KPI thành hai hàng, sau đó xem lại trang Dataset và tuyến về Dashboard. Dataset files opened/hashed=0; model/research execution và external API=0. Screenshot persistence, viewport matrix, pandas pin mismatch cùng provenance PENDING vẫn chưa được giải quyết; không được nhóm xác nhận học thuật thay.


## H? tr? AI ? B??c 9D.3

Codex h? tr? k?t n?i trang Data Analytics v?i c?c b?ng t?ng h?p EDA, PNG v? schema metadata ?? nghi?m thu; t?o allowlist c? ki?m tra SHA-256, validation, Streamlit view v? regression tests. Kh?ng m? n?i dung b?ng daily per-date, dataset, model, ho?c th?c hi?n EDA/inference. Nh?m c?n ki?m ch?ng c?ch ??c bi?u ??, nh?n x?t v? gi?i h?n h?c thu?t; c?c tr??ng nh?n x?t/decision c?a sinh vi?n v?n gi? nguy?n tr?ng th?i. Runtime browser screenshot/viewport QA ch? ???c ghi PASS n?u c? b?ng ch?ng tr?c ti?p; AI kh?ng x?c nh?n h?c thu?t thay nh?m.


Ki?m ch?ng 9D.3: 12 regression tests m?i v? full suite 1.044 passed; 1.032 node ID tr??c ?? ???c gi? nguy?n. Service x?c minh SHA/schema cho 36 ngu?n content-allowlisted (g?m metadata, 18 b?ng CSV, hai register v? 12 PNG); b?ng daily theo ng?y ch? c? trong hash-only inventory v? kh?ng ??c n?i dung. AppTest x?c nh?n render 6 tabs, 7 Plotly charts v? gallery 12 m?c; Streamlit server ?? startup/stop local. Browser host kh?ng kh? d?ng n?n screenshot, viewport matrix v? browser navigation gi? PENDING. Pandas 3.1.1/requirements 3.0.6 mismatch kh?ng ???c s?a. Academic acceptance do nh?m th?c hi?n sau.

Hi?u ch?nh minh b?ch ph?m vi 9D.3: trong th?m d? schema ban ??u ?? ??c nh?m 2 d?ng ??u c?a b?ng daily aggregate tr??c khi th?m quy t?c lo?i tr?. Kh?ng s? d?ng b?ng n?y cho UI/analysis v? service cu?i kh?ng ??c n?i dung; nh?ng ??y v?n l? vi ph?m gi?i h?n truy c?p ?? n?u, ???c ??nh FAIL blocking trong acceptance. Handoff readiness 9D.4=false; kh?ng che gi?u s? ki?n.


## H? tr? AI ? B??c 9D.3.1

AI h? tr? r? so?t h? s? incident, si?t access gate c?a Analytics tr??c content I/O, th?m synthetic security tests v? l?p h? s? remediation. Kh?ng m?/b?m daily_demand.csv ho?c dataset, kh?ng ch?y EDA/t?nh l?i th?ng k?, kh?ng n?p model/predict/fit/refit, kh?ng g?i API. Nh?m c?n t? review source v? audit, ??nh gi? b?t ??nh v? Figure 02 v? quy?t ??nh vi?c ??ng incident; historical FAIL kh?ng b? x?a. Academic acceptance v? operational readiness v?n false.


## H? tr? AI ? B??c 9D.3.2

AI h? tr? ??i chi?u digest metadata b?n m?c, x?c minh provenance/chronology Figure 02, vi?t helper thu?n cho snapshot metadata v? synthetic tests. Kh?ng ??c/hash daily_demand.csv ho?c dataset, kh?ng ch?y EDA/t?nh l?i th?ng k?, kh?ng n?p model/predict/fit/transform/API. Nh?m c?n xem x?t gi?i h?n digest pre-patch v? t? quy?t ??nh ngo?i l?/??ng incident; kh?ng c? quy?t ??nh h?c thu?t ho?c ngo?i l? n?o ???c AI c?p.


## H? tr? AI ? B??c 9D.3.3

AI h? tr? ??i chi?u h? s? incident/exception, ki?m tra access-control v? h?i quy, l?p snapshot b?o v?, v? chu?n b? h? s? DEC-01?DEC-05. Kh?ng c? approval, danh t?nh th?nh vi?n hay ch? k? n?o ???c t?o gi?; quy?t ??nh ngo?i l? v? ??ng incident ???c ?? nh?m x?c nh?n. Kh?ng ??c/b?m daily aggregate b? h?n ch? ho?c dataset; kh?ng n?p model, predict, fit/refit, transform, ch?y EDA, t?nh l?i th?ng k? hay g?i API. Historical ANA-47 FAIL, gi?i h?n snapshot pre-patch, v? c?c provenance PENDING ???c gi? nguy?n.


## H? tr? AI ? B??c 9D.3.3 (quy?t ??nh nh?m)

Sau x?c nh?n DEC-01?DEC-05 t? ng??i d?ng b?o c?o quy?t ??nh c?a nh?m, AI ghi nh?n confirmation theo ??ng n?i dung, ph? duy?t ngo?i l? gi?i h?n cho kho?ng tr?ng evidence l?ch s? v? c?p nh?t h? s? ??ng incident/nghi?m thu b? sung. Kh?ng thay ??i historical ANA-47 FAIL ho?c bi?n historical compliance th?nh PASS. Ch? s?a JSON/CSV v? t?i li?u; t?i s? d?ng tests v? source/test kh?ng ??i. Kh?ng ??c/b?m dataset hay artifact b? h?n ch?, kh?ng n?p model, predict, fit/refit, transform ho?c ch?y EDA. Nh?m v?n t? ch?u tr?ch nhi?m xem x?t h?c thu?t; academic acceptance v? operational readiness v?n false.


## H? tr? AI ? B??c 9D.4

AI h? tr? l?p SHA baseline, ??i chi?u handoff/canonical summary, t?o s?u integration tests, ki?m th? ?i?u h??ng v? ghi h? s? t?ch h?p. Kh?ng s?a model, research artifacts, source dataset, split ho?c canonical metrics; kh?ng n?p/predict/fit/transform, kh?ng ch?y l?i EDA, kh?ng truy c?p/b?m dataset ho?c restricted artifact. Browser access host kh?ng s?n c? n?n screenshot/responsive QA ???c ?? PENDING. Historical ANA-47 FAIL v? ngo?i l? ?? ???c nh?m duy?t ???c gi? nguy?n. Nh?m v?n ch?u tr?ch nhi?m ki?m ch?ng h?c thu?t v? nh?n ??nh nghi?n c?u.
## Hỗ trợ AI ở Bước 9E

AI hỗ trợ xác minh handoff, dựng source registry allowlist có checksum, tích hợp các summary aggregate và PNG đã nghiệm thu vào trang Model Evaluation, bổ sung fail-closed service/tests và lập báo cáo/handoff. Nhóm cần tự kiểm tra nguồn, hiểu và chỉnh sửa mã, xác nhận cách diễn giải học thuật và chịu trách nhiệm nghiệm thu. Không nạp model, predict, fit/refit, chạy CV/tuning/Final Test, đọc hoặc băm dataset/restricted rows, chạy lại EDA, tính lại metric hoặc gọi external API. Academic acceptance và operational readiness vẫn false.


## H? tr? AI ? B??c 9F.1

Codex h? tr? t?ch h?p UI Demand Prediction v?i canonical input contract, vi?t adapter chu?n b? calendar/request, t?i s? d?ng validator/prediction/export services, b? sung 9 synthetic tests v? l?p h? s? verification. Full suite ??t 1.095 passed, b?o to?n 1.086 node ID c?; kh?ng n?p model, kh?ng actual prediction, fit/refit/transform, kh?ng truy c?p ho?c hash dataset/restricted artifacts, kh?ng g?i API. C?c test predictor ch? l? fake trong isolated pytest. Nh?m c?n t? ki?m tra v? gi?i th?ch calendar/weather assumptions, code v? gi?i h?n; academic acceptance v? operational readiness v?n false.
## Hỗ trợ AI khi hoàn thiện ứng dụng demo

AI hỗ trợ nối Demand Prediction với các service hiện có, bổ sung local-demo authorization được khóa theo model và fingerprints, thêm lựa chọn chủ động dùng chung weather assumptions trong 24 giờ, hiển thị prediction/summary/chart/CSV, và ẩn hai placeholder pages khỏi navigation. AI cập nhật hai pin NumPy/pandas theo môi trường đã lưu cùng fitted model. Không sửa model, research artifacts, canonical metrics hoặc dữ liệu.

AI chạy synthetic regression tests, full pytest (1,097 passed; 1,095 node ID cũ được bảo toàn), pip check và Streamlit/AppTest verification. Qua app thực tế, AI nạp fitted model đã xác minh và chạy một prediction 1 dòng cùng một batch prediction 24 dòng trên hypothetical inputs; không có ground truth nên không tính accuracy metrics. Không research fit/refit, không truy cập dataset, không gọi external API. Requirements vẫn còn 37 pin khác lệch runtime; không thay đổi hàng loạt.

Nhóm cần tự kiểm tra mã adapter, input contract, giả định calendar và normalized weather, CSV, kết quả demo cùng giới hạn nghiên cứu; nhóm chịu trách nhiệm hiểu mã và tự hoàn thiện diễn giải học thuật. Academic acceptance và operational readiness vẫn false.
*** End of File


## Tinh giản Demand Prediction UI (hoàn thiện demo)

AI hỗ trợ chỉnh trang dự đoán và thêm adapter để ánh xạ lựa chọn tiếng Việt sang canonical 11 raw features; tái sử dụng Model Service, Prediction Service, validator và CSV exporter. Nhóm cần tự kiểm tra luồng adapter, nhất là quy ước Sunday=0, quy tắc workingday, mapping mùa/thời tiết và giả định thời tiết. Mapping mùa lấy từ `data/raw/Readme.txt` của bộ dữ liệu đã dùng (1 xuân, 2 hạ, 3 thu, 4 đông); khác biệt với tài liệu UCI khác vẫn được lưu ý, và mùa vẫn do người dùng chọn chứ không suy ra từ ngày. Nhiệt độ/cảm nhận và gió dùng mức tương đối giả định 0,25/0,50/0,75; không gắn °C hoặc đơn vị vật lý. Độ ẩm nhập phần trăm rồi chia 100 theo Readme.

Kiểm tra bằng AppTest với input giả định ngày 15/06/2026 và mùa hạ: một giờ trả 481.55; 24 giờ trả 24 dòng, tổng 5090.18, trung bình 212.0908, cao nhất 481.55 lúc 08:00, thấp nhất 4.14 lúc 03:00. Không có ground truth; đây không phải đánh giá độ chính xác hay dự báo vận hành. Không fit/refit, không chạy lại nghiên cứu và không truy cập dataset. Nhóm cần tự thử các lựa chọn, xem cách dữ liệu được chuyển sang contract và giải thích giới hạn trước khi trình bày.


## Chuẩn bị bản nộp riêng

Codex hỗ trợ khử định danh, tạo bằng chứng runtime, chuẩn bị Git LFS và kiểm thử bản nộp. Xem [biên bản toàn vẹn](submission_integrity_report.md).
