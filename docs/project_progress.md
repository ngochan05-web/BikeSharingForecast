# Tiến độ dự án BikeSharingForecast

> Trạng thái chung: Baseline CV và Linear Regression CV đã có artifact; Random Forest CV tuning/reporting kỹ thuật đang ở Bước 7D.4. Chưa dùng outer validation/test đánh giá mô hình cuối; academic acceptance=false.
> Trạng thái chung: Bước 1–6 có sản phẩm/thí nghiệm kỹ thuật; nghiệm thu học thuật do nhóm thực hiện. Random Forest và Gradient Boosting handoff vẫn PENDING. Bước 7A.1 xác nhận contract kỹ thuật cho Baseline CV hồi cứu; chưa chạy CV. Toàn suite hiện có 402 pytest items passed. Test chưa đánh giá; tuning, chọn mô hình cuối, phân tích lỗi, demo và báo cáo cuối chưa hoàn tất.

| Bước | Nội dung | Trạng thái | Minh chứng / ghi chú |
|---:|---|---|---|
| 1 | Xác định bài toán | Hoàn tất | Các quyết định nghiên cứu được nhóm xác nhận ngày 2026-11-27 |
| 2 | Thu thập và tìm hiểu dữ liệu | Hoàn tất kỹ thuật | Nhóm xác nhận đã chạy trực tiếp lệnh pytest; 11/11 test và JSON riêng thành công |
| 3 | Làm sạch dữ liệu | Chờ nghiệm thu | 17.379×18; đủ dữ liệu/báo cáo; toàn bộ 26 test passed; chờ nhận xét/xác nhận nhóm |
| 4 | EDA | Hoàn tất kỹ thuật, chờ nghiệm thu học thuật | 12 PNG, 19 bảng thống kê, 2 bảng tổng hợp và 2 JSON; nhận định/quyết định của nhóm còn chờ xác nhận |
| 5 | Chuẩn bị đặc trưng | Phần A-E hoàn thành kiểm tra kỹ thuật, chờ nhóm rà soát | Chia thời gian; 20 đặc trưng ứng viên; encoding/scaling và hai Pipeline tiền xử lý fit trên train; 116 cột sparse; Phần E kiểm tra artifact, schema, split và bàn giao; toàn suite 181/181 test passed; notebook 04 chạy 38/38 code cell. Không huấn luyện; quyết định đặc trưng và nghiệm thu học thuật chờ nhóm |
| 6 | Huấn luyện mô hình | Có thí nghiệm ban đầu, chờ hoàn tất đánh giá và nghiệm thu | Baseline, Linear Regression, Random Forest, Gradient Boosting có train/validation; Gradient Boosting 6D.4 còn visual QA pending. Test chưa đánh giá; CV/tuning, chọn mô hình cuối và nghiệm thu học thuật chưa hoàn tất |
| 7 | Đánh giá mô hình | Bước 7A.1 xác nhận thiết kế; Baseline CV sẵn sàng kỹ thuật, chưa thực thi | Gap=0 theo giả định nghiên cứu; schema 18 và origin 00:00 hằng ngày được nhóm xác nhận; không có CV metrics; test chưa đánh giá |
| 8 | Phân tích lỗi và giới hạn | Chưa bắt đầu | — |
| 9 | Triển khai demo | Chưa bắt đầu | — |
| 10 | Báo cáo, trình bày, demo, vấn đáp | Chưa bắt đầu | — |

## Bước 6B.3 — Báo cáo Linear Regression (2026-12-06)

Hoàn tất kỹ thuật: năm artifact huấn luyện gốc được kiểm tra; các metric validation được tính lại và khớp artifact; timestamp/actual được đối chiếu với dự đoán Baseline. Tái fit đúng cấu hình trên train chỉ để trích xuất 116 hệ số, sau đó đối chiếu dự đoán và metric train/validation với artifact gốc. Không fit, predict hoặc đánh giá test. Tạo `linear_regression_coefficients.csv`, 12 dòng gợi ý nhận định để nhóm tự viết, báo cáo JSON và sáu PNG. Sáu ảnh được mở kiểm tra trực quan; notebook 05 chạy 9/9 code cell bằng kernel từ `.venv`. Reporting test: 6/6 passed; toàn suite: 269/269 passed; `pip check` sạch; SHA-256 của 79 file bảo vệ khớp.

Các giới hạn: hệ số không phải feature importance hay tác động nhân quả; đa cộng tuyến, đặc trưng xác định từ nhau, One-Hot đầy đủ cùng intercept và scale số làm hạn chế diễn giải. Sáu mục bằng chứng đặc trưng trước đây thiếu snapshot số liệu cũ nên chưa thể dựng lại chênh lệch cũ-mới; nhóm cần rà soát. `academic_acceptance=false`; test chưa được đánh giá.

## Điều kiện hoàn tất Bước 1

- [x] Có khung xác định bài toán, biến mục tiêu và đơn vị dự đoán.
- [x] Có mục tiêu, câu hỏi nghiên cứu, baseline, mô hình và độ đo dự kiến.
- [x] Có phương pháp chia dữ liệu theo thời gian và nguyên tắc chống leakage.
- [x] Có phạm vi, giới hạn và cách diễn giải giai đoạn 2026–2028.
- [x] Có tài liệu quản trị dự án và nhật ký AI.
- [x] Nhóm đã xác nhận các quyết định nghiên cứu Bước 1.
- [x] Nhóm đã yêu cầu thực hiện Bước 2.

## Nhật ký quyết định

| Ngày | Quyết định | Trạng thái | Người xác nhận | Lý do / bằng chứng |
|---|---|---|---|---|
| 2026-11-27 | `cnt` là mục tiêu theo giờ, toàn hệ thống; chân trời 24 giờ | Đã xác nhận | Nhóm | Phù hợp định hướng vận hành và `hour.csv` |
| 2026-11-27 | Hourly Mean là baseline chính; hai baseline bổ sung | Đã xác nhận | Nhóm | Phản ánh chu kỳ giờ, vẫn đơn giản và dễ giải thích |
| 2026-11-27 | MAE chính; RMSE, R² bổ sung; mục tiêu cải thiện 20% | Đã xác nhận | Nhóm | MAE diễn giải trực tiếp bằng lượt thuê/giờ |
| 2026-11-27 | Dự đoán âm về 0; giữ thập phân khi đánh giá | Đã xác nhận | Nhóm | Tách quy tắc nghiệp vụ khỏi độ chính xác tính toán |
| 2026-11-27 | Chia thời gian 60/20/20; TimeSeriesSplit; seed 42 | Đã xác nhận | Nhóm | Đánh giá trung thực theo thời gian và tái lập |
| 2026-11-27 | TP.HCM có điều kiện; 2026–2028 ưu tiên kịch bản/dữ liệu mới | Đã xác nhận | Nhóm | UCI 2011–2012 không đủ cho tuyên bố dự báo thực tế hiện đại |
| 2026-11-27 | Bốn hàm khảo sát, notebook và ba báo cáo Bước 2 đã chạy | Chờ nghiệm thu | — | 11/11 test passed; nhóm còn phải giải thích và xác nhận |
| 2026-11-27 | Nhóm xác nhận chạy Bước 2 trực tiếp trong Terminal VS Code | Đã xác nhận kỹ thuật | Nhóm | Lệnh có `--basetemp=.pytest_tmp -p no:cacheprovider`; 11/11 test và JSON riêng thành công |
| 2026-11-27 | Bước 3 giữ bản ghi quan sát, không thêm 165 giờ và không xóa ngoại lai hợp lệ | Chờ nghiệm thu | — | 17.379 dòng được giữ; chỉ thêm timestamp; 26/26 test passed |
| 2026-11-27 | EDA chỉ dùng train dự kiến, mốc cắt theo ranh giới ngày không dựa vào cnt | Đang thực hiện | — | Train 10.437; validation 3.478; test 3.464; 34/34 test hiện tại passed |
| 2026-11-27 | Hoàn thiện kỹ thuật EDA Phần B trên train | Chờ nhóm nghiệm thu | — | 4 biểu đồ, 6 bảng; 39/39 test passed; không dùng validation/test; nhóm tự viết nhận định |
| 2026-11-27 | Hoàn thiện kỹ thuật EDA Phần C trên train | Chờ nhóm nghiệm thu | — | Tích lũy 9 biểu đồ, 12 bảng; 45/45 test passed; nhãn mùa/thời tiết trung tính; nhóm tự viết nhận định |
| 2026-11-27 | Hoàn thiện kỹ thuật EDA Phần D trên train | Chờ nhóm nghiệm thu | — | Tích lũy 12 biểu đồ, 19 bảng; workingday/holiday và ma trận tương quan; nhóm tự viết nhận định |
| 2026-11-27 | Hoàn thiện kỹ thuật EDA Phần E trên train | Chờ nhóm nghiệm thu học thuật | — | Tổng hợp 12 observations, bảng bằng chứng đặc trưng và báo cáo JSON; 52/52 test passed; notebook 14/14 code cell không lỗi; bảo toàn phần nhóm tự nhập; Bước 5 chưa bắt đầu |
| 2026-11-27 | Rà soát chênh lệch 47 passed/5 errors khi chạy pytest | Đã khắc phục điều kiện môi trường | — | Năm test dùng `tmp_path` bị ảnh hưởng khi `.pytest_tmp` do tài khoản sandbox khác sở hữu; mã nghiệp vụ không lỗi. Hai lần chạy liên tiếp đạt 52/52; xóa thư mục tạm do Codex tạo để Terminal người dùng tự tạo lại bằng tài khoản hiện tại |
| 2026-12-03 | Bước 5 Phần A: chia tập theo thời gian và xác định schema đặc trưng | Hoàn thành kỹ thuật, chờ nhóm rà soát | — | 17.379 dòng chia theo scope; 3 báo cáo tạo; module và notebook chạy; 66/66 test passed; checksum các file dữ liệu và scope khớp. Nhóm cần rà soát schema/khả năng sẵn có của thời tiết; không thực hiện Phần B hoặc Bước 6 |
| 2026-12-03 | Bước 5 Phần C: One-Hot Encoding và StandardScaler | Hoàn thành kỹ thuật, chờ nhóm rà soát | — | Scikit-learn 1.9.1; encoder/scaler fit train-only; 103 One-Hot + 8 numerical + 5 binary = 116 cột minh họa; module chạy; notebook 18/18 code cell; toàn suite 139/139 test passed; hai PNG được xem trực tiếp; 13 đầu vào bảo vệ không đổi. Nhóm cần xác nhận lựa chọn tiền xử lý; chưa tạo Pipeline/ColumnTransformer hoặc huấn luyện |
| 2026-12-03 | Bước 5 Phần D: Pipeline và ColumnTransformer | Hoàn thành kỹ thuật, chờ nhóm rà soát | — | Hai Pipeline fit riêng trên train, mỗi cấu hình transform ba tập thành ma trận CSR 116 cột; 30 test Part D và toàn suite 169/169 passed; notebook 28/28 code cell thực thi; hai hình được xem trực tiếp; 18 đầu vào bảo vệ không đổi. Không huấn luyện mô hình; Phần E chưa bắt đầu |
| 2026-12-05 | Bước 5 Phần E: tổng hợp, nhất quán và bàn giao | Hoàn thành kiểm tra kỹ thuật, chờ nhóm rà soát | — | Tạo manifest 22 artifact A-D, register 20 đặc trưng, bảng validation checks, prediction input contract, modeling handoff và final report. Hai Pipeline mới chỉ được fit trên X_train và transform để kiểm tra schema; toàn suite 181/181 test passed; notebook 38/38 code cell chạy trong bản sao cô lập bằng `.venv`; checksum 30/30 file bảo vệ khớp; không huấn luyện. Academic review pending; Bước 6 chưa bắt đầu |

## Quy tắc chuyển bước

Không tự động chuyển sang bước tiếp theo. Bước 5 chỉ bắt đầu khi nhóm yêu cầu rõ ràng; yêu cầu đó không làm thay đổi trạng thái nghiệm thu học thuật của Bước 4. Nhóm vẫn cần hoàn thiện và giải thích 12 biểu đồ, viết nhận định, kiểm tra trực quan PNG và nghiệm thu Bước 4.

# Bước 5 — Phần C: Encoding và Scaling

| Ngày | Hỗ trợ | Minh chứng kỹ thuật | Còn chờ nhóm |
|---|---|---|---|
| 2026-12-03 | Triển khai hỗ trợ tiền xử lý categorical/numerical/binary trên schema 20 cột | Scikit-learn 1.9.1; encoder/scaler fit train-only; 103 One-Hot + 8 numerical + 5 binary = 116 cột minh họa; module chạy; notebook 18/18 code cell; toàn suite 139/139 test passed; hai PNG được xem trực tiếp; 13 đầu vào bảo vệ không đổi | Nhóm cần giải thích và xác nhận cách mã hóa/scale, cách xử lý category mới, cấu hình ứng viên và giới hạn đặc trưng dư thừa. Chưa tạo Pipeline/ColumnTransformer, chưa huấn luyện; nghiệm thu học thuật vẫn chờ nhóm |

# Bước 6 — Phần A: Baseline và hệ thống metric

| Ngày | Hỗ trợ | Bằng chứng kỹ thuật | Còn chờ nhóm |
|---|---|---|---|
| 2026-12-05 | Xây dựng ba baseline lịch sử, hàm MAE/RMSE/R², luồng báo cáo train/validation và notebook 05 | Python 3.13.7; scikit-learn 1.9.1; fit trên 10.437 dòng train; đánh giá train/validation; 5 biểu đồ; không dự đoán/đánh giá test. Weighted mean từ năm bảng train khớp mean `cnt` trực tiếp. Toàn suite 208/208 passed; notebook 5/5 code cell thực thi không lỗi; `pip check` sạch. Đã sửa trường `reference_mae` trong bảng cải thiện và thêm regression test. | Nhóm cần đọc và giải thích mã, tự viết nhận định trong `baseline_observations.csv`, kiểm tra trực quan và xác nhận lựa chọn học thuật. Phần 6A chờ nghiệm thu; chưa thực hiện 6B. |

# Bước 6 — Phần B: tiền kiểm

| Ngày | Hỗ trợ | Bằng chứng kỹ thuật | Còn chờ nhóm |
|---|---|---|---|
| 2026-12-05 | Kiểm tra đầu vào và tính nhất quán trước Linear Regression | 208/208 test passed; `pip check` sạch; split thực tế là 10.437/3.478/3.464, schema X là 11 cột; weighted mean từ 7 bảng train khớp trực tiếp; 6 CSV, 1 JSON, 5 PNG baseline hợp lệ. Sửa thông báo inventory của module baseline để đếm rõ 6 CSV và 1 JSON. Hash 79 dữ liệu/báo cáo EDA, preprocessing và baseline được so sánh trước/sau; chỉ `baseline_report.json` đổi để liệt kê chính nó và lưu kết quả kiểm thử đã chạy. | Chưa xây dựng hoặc fit Linear Regression. Theo `AGENTS.md`, nhóm phải trực tiếp hoàn thiện phần lập trình mô hình cốt lõi; nhóm cần viết phần fit/predict/evaluate, giải thích code và xác nhận quyết định clipping trước khi có thể review tiếp. |
| 2026-12-05 | Phần 6B.1: khởi tạo module và khung Pipeline | Tạo factory Pipeline mới/chưa fit, validator X/y, helper clipping ứng viên và 28 test scaffold; entry point chỉ báo trạng thái. Toàn suite 236/236 passed; `pip check` sạch; hash 79 file dữ liệu/đầu ra bảo vệ không đổi. Không fit hoặc predict dữ liệu nghiên cứu. | Nhóm cần tự hoàn thiện ba hàm fit/predict/evaluate, xác nhận clipping, bổ sung acceptance tests cho synthetic fit/predict và rà soát học thuật. Phần 6B chưa hoàn thành. |

## Ghi nhận Bước 6B.2 — kiểm tra trạng thái (2026-12-05)

Kiểm tra bằng Python trong `.venv`: toàn bộ 236 test hiện có đạt; `pip check` sạch. Entry point `python -m src.linear_regression_model` chạy và xác nhận chưa huấn luyện, chưa có metric, chưa đánh giá test. Ba hàm `fit_linear_regression`, `predict_with_diagnostics` và `evaluate_linear_regression` vẫn chờ nhóm hoàn thiện; chưa có thay đổi mô hình hoặc dữ liệu nghiên cứu. SHA-256 của 79 tệp raw/cleaned/EDA/preprocessing/baseline trước và sau kiểm tra khớp. Trạng thái này chỉ xác nhận kiểm tra kỹ thuật hiện tại, không phải nghiệm thu học thuật.

## Bước 6B.2.1 — review fit Linear Regression (2026-12-05)

Workspace tại thời điểm review vẫn có `NotImplementedError` trong `fit_linear_regression()` (dòng 140–148), nên chưa có implementation của nhóm để review và chưa thể chạy acceptance test qua hàm này. Test hiện có: 28/28 trong file Linear Regression và 236/236 toàn suite đạt. Smoke test riêng trên 48 dòng synthetic xác nhận factory Pipeline có thể fit, preprocessing tạo CSR `(48, 116)`, hệ số hữu hạn và predict 48 dòng; lời gọi hàm fit mục tiêu vẫn ném `NotImplementedError`. Không fit dataset nghiên cứu, không tạo metric. `pip check` sạch; checksum 79 file được bảo vệ không đổi. Nhóm cần triển khai hàm fit trước khi có thể bổ sung/chạy acceptance tests của hàm đó.

## Cập nhật review Bước 6B.2.1 — fit đã được nhóm triển khai (2026-12-05)

Review hiện tại của `fit_linear_regression()` xác nhận hàm gọi `validate_model_inputs(X_train, y_train)`, tạo Pipeline mới bằng `build_linear_regression_pipeline()`, fit trên đúng X/y truyền vào và trả Pipeline. Bổ sung 3 acceptance test function trên synthetic data; test xác nhận fitted state, CSR 48×116, hệ số hữu hạn, predict, tính độc lập giữa hai lần fit, encoder/scaler học đúng từng tập fit, không mutate đầu vào, và từ chối schema/index/target không hợp lệ. Test module: 31/31 passed; toàn suite: 239/239 passed; `pip check` sạch. Không huấn luyện dataset nghiên cứu, không tạo metric nghiên cứu, không đánh giá test. Hai hàm predict/evaluate vẫn chưa triển khai; nghiệm thu học thuật vẫn chờ nhóm.

## Bước 6B.2.2 — Predict with Diagnostics (2026-12-06)

Triển khai `predict_with_diagnostics()` theo contract nhóm cung cấp: kiểm tra schema, xác nhận Pipeline fitted, gọi predict mà không fit lại, kiểm tra shape/tính hữu hạn, giữ index trong hai Series raw/clipped, và tính đủ 10 diagnostics. Bổ sung 9 ca acceptance (40 test module tổng); kết quả 40/40 module và 248/248 toàn suite passed. `pip check` sạch; entry point báo Evaluate đang chờ nhóm và không tải/fit dữ liệu nghiên cứu. SHA-256 của 79 artifact dữ liệu/EDA/preprocessing/baseline bảo vệ khớp trước/sau. Chưa huấn luyện trên dataset nghiên cứu, chưa có metric thực nghiệm, chưa đánh giá test. Clipped prediction hiện chỉ được trả như một góc nhìn chẩn đoán; nhóm chưa xác nhận chính sách clipping cho đánh giá chính. Nhóm cần đọc, kiểm chứng và viết lại/chỉnh sửa mã theo hiểu biết; Evaluate vẫn chưa triển khai, nghiệm thu học thuật chưa được xác nhận.

## Bước 6B.2.3 — Evaluate Linear Regression (2026-12-06)

Triển khai `evaluate_linear_regression()` nhận `y_true`, raw/clipped predictions và split train/validation. Hàm kiểm tra kiểu Series, index, số mẫu, giá trị hữu hạn, target không âm, clipped không âm và tính nhất quán clipped = max(raw, 0); sau đó tái sử dụng `validate_regression_inputs()` và `calculate_regression_metrics()` để trả riêng raw/clipped metrics. R² không xác định giữ nguyên `None` cùng trạng thái từ module metrics. Test module: 51/51 passed; toàn suite: 259/259 passed; `pip check` sạch; module entry point chạy mà không tải/fit dataset nghiên cứu. SHA-256 của 79 artifact dữ liệu/EDA/preprocessing/baseline bảo vệ không đổi. Không tạo metric thực nghiệm, không đánh giá test. Clipped metrics chỉ được trình bày so sánh; chính sách metric chính vẫn chờ nhóm xác nhận. Nhóm cần hiểu, kiểm chứng mã và tự xác nhận quyết định clipping; nghiệm thu học thuật chưa được đánh dấu.


## Chuẩn hóa và đối chiếu hướng dẫn giảng viên (2026-12-06)

Đã xác nhận PDF hướng dẫn có thể đọc và trích xuất văn bản trên 3/3 trang. Bản Markdown theo trang được lưu tại `document/Huong_Dan_Do_An_CuoiKy.md`; thứ tự và nội dung trích xuất được kiểm tra tự động, bảng tiêu chí giữ bố cục cột dạng văn bản. Đây là kiểm tra nội dung văn bản; chưa xác minh bằng render trực quan từng trang PDF.

Hướng dẫn giảng viên yêu cầu quy trình 10 bước; báo cáo EDA có ít nhất 5 biểu đồ kèm nhận định; ít nhất 2 mô hình so sánh baseline; đánh giá phù hợp gồm CV/tinh chỉnh trong pipeline; phân tích lỗi/giới hạn; sản phẩm báo cáo, mã chạy được, README/requirements, và trình bày/demo/vấn đáp. Điểm tổng là 10: Câu 1 (4), Câu 2 (4), Câu 3 (2). AI được dùng để giải thích lỗi/API và gợi ý hướng tiếp cận nhưng phải khai báo; không nộp mã hoặc phân tích do AI sinh toàn bộ; từng thành viên phải giải thích và chỉnh sửa được mã.

Đối chiếu trạng thái: Bước 1–5 cùng baseline và các helper fit/predict/evaluate đã có sản phẩm kỹ thuật theo nhật ký; các kết quả kỹ thuật không thay thế phần nhóm viết nhận định, giải thích và nghiệm thu. Bước 6 chưa có bằng chứng hoàn thành yêu cầu huấn luyện ít nhất hai mô hình; các bước đánh giá mô hình/CV/tinh chỉnh, phân tích lỗi, demo (nếu chọn), báo cáo cuối, slide và vấn đáp còn phải thực hiện hoặc xác nhận. Không tuyên bố đạt CLO hoặc nghiệm thu học thuật.

`README.md` trước đó còn ghi 181 test và Bước 6 chưa bắt đầu, không còn khớp với các mục tiến độ mới hơn; phần trạng thái README đã được cập nhật để phản ánh 259 test và vị trí hiện tại ở Bước 6B.2.3, chưa huấn luyện Linear Regression và chưa đánh giá test.


## Bước 6B.2.4 — Linear Regression ban đầu (2026-12-06)

- Nhóm xác nhận trước khi fit: clipped prediction max(0, raw) là kết quả chính; MAE là metric chính, RMSE/R² bổ sung; giữ raw metrics; không làm tròn trước khi tính. Nhóm chọn schema ứng viên cố định 20 đặc trưng cho thử nghiệm đầu, chưa feature selection.
- Phạm vi: train 10.437 dòng; validation 3.478 dòng. Test 3.464 dòng giữ nguyên theo ranh giới, không tạo X/y, không predict và không tính metric. Không shuffle, tuning hoặc cross-validation.
- LinearRegression dùng fit_intercept=True, positive=False. Pipeline preprocessing fit trên train. Ma trận sau preprocessing: train CSR (10437, 116), validation CSR (3478, 116); 116 hệ số hữu hạn, không có fit warning.
- Train raw: MAE 44.330053, RMSE 60.074561, R² 0.801617; clipped: MAE 41.337005, RMSE 58.494573, R² 0.811915.
- Validation raw: MAE 104.075265, RMSE 142.507998, R² 0.563360; clipped: MAE 103.490650, RMSE 142.394524, R² 0.564055.
- Clipped validation MAE thấp hơn Hourly Mean 22.827684% trên cùng 3.478 quan sát; mục tiêu nghiên cứu ban đầu giảm ít nhất 20% đạt trong lần validation này. Đây không phải kết quả test hay bằng chứng hiệu quả thực tế lâu dài. Mức giảm so với Global Mean là 44.877555%; so với Hour × Workingday Mean là 17.761859%.
- Dự đoán âm: train 1.057/10.437 (10.127431%); validation 107/3.478 (3.076481%). Clipping đưa các giá trị âm về 0.
- Đã rà soát đủ 20 mục feature register: 14 pending và 6 có cờ evidence changed (hr, weekday, workingday, is_weekend, is_rush_hour, day_period). Register không lưu snapshot bằng chứng cũ, nên không thể xác định chênh lệch số liệu trước/sau. Bằng chứng hiện tại, tác động, khả năng leakage và giới hạn được ghi trong training report. Không phát hiện cột leakage trong schema; nhóm vẫn cần xem xét lại sáu mục và xác nhận lựa chọn cuối.
- Tạo năm artifact trong outputs/models/linear_regression/: metrics, baseline comparison, validation predictions, prediction diagnostics và training report JSON. Bảng dự đoán validation có 3.478 dòng; không tạo dự đoán test.
- Kiểm tra: module chạy thành công; test module 55 passed; toàn suite 263 passed, không failed/error/skipped; pip check báo No broken requirements found; JSON đọc nghiêm ngặt được. 79 file bảo vệ khớp SHA-256.
- Đây là kết quả kỹ thuật của lần thử Linear Regression đầu, không phải nghiệm thu học thuật hay hoàn tất Bước 6. Nhóm cần kiểm chứng và giải thích mã/kết quả, rà soát các mục feature còn pending, tự viết nhận định và tiếp tục các phần theo hướng dẫn giảng viên.


## Bước 6B.4 — Nghiệm thu kỹ thuật Linear Regression (2026-12-06)

Không fit lại mô hình và không truy cập target test. Kiểm tra 14 artifact hiện có: 8 bảng/báo cáo và 6 PNG; tính lại metrics validation từ prediction lưu; đối chiếu residual/error, timestamp/actual với baseline, clipping, baseline improvement, 116 coefficient, thứ hạng và intercept; kiểm tra notebook 05 (9/9 code cell thực thi, 0 lỗi), mã nguồn và test isolation. Tạo manifest 14 artifact, bảng 22 kiểm tra (19 PASS, 0 FAIL, 3 PENDING), handoff JSON và final report JSON. Toàn suite đạt 274/274; pip check sạch; 93/93 checksum trước nghiệm thu khớp.

Ba mục PENDING là rà soát 20 quyết định đặc trưng (đặc biệt sáu dấu hiệu evidence changed nhưng không còn snapshot số liệu cũ), nhóm tự viết 12 nhận định trong observations, và nghiệm thu học thuật. Đây không phải lỗi kỹ thuật. Test/CV/tuning/mô hình khác chưa thực hiện; chưa bắt đầu Bước 7.


## Bước 6C.1 — Random Forest Regressor (2026-12-06)

Đã tạo `src/random_forest_model.py` với Pipeline mới dùng tree preprocessing và `RandomForestRegressor`; cấu hình thí nghiệm ban đầu gồm 100 cây, `random_state=42`, `n_jobs=2`. Có 16 kiểm thử synthetic cho factory/clone, fit, sparse preprocessing, validation, predict/clipping/diagnostics, evaluate và tính lặp lại; toàn suite đạt 290/290. Entrypoint mặc định chỉ báo trạng thái, không tải hoặc fit dữ liệu nghiên cứu. Chưa huấn luyện thực tế tại thời điểm hoàn tất 6C.1; nghiệm thu học thuật do nhóm thực hiện.

## Bước 6C.2 — Thí nghiệm Random Forest ban đầu (2026-12-06)

Nhóm xác nhận schema 20 đặc trưng ứng viên và chính sách clipped prediction cho lần thử ban đầu. Quyết định này không chốt schema cuối; Feature Decision Register và sáu mục evidence changed được giữ nguyên. Fit một lần trên train 10.437 dòng; validation 3.478 dòng; test 3.464 dòng chỉ được giữ ở trạng thái bảo vệ và không được fit/predict/đánh giá. Pipeline tạo CSR (10.437, 116) và (3.478, 116); thời gian fit gốc 49,823 giây.

Clipped train metrics: MAE 9,671087; RMSE 15,715991; R² 0,986423. Clipped validation: MAE 90,098895; RMSE 123,335567; R² 0,672944. Validation MAE thấp hơn Hourly Mean 32,813831% và Linear Regression 12,940063%. Không có prediction âm; đây là kết quả ban đầu, không phải kết luận overfitting hay lựa chọn mô hình cuối. Toàn suite đạt 296/296; pip check sạch; 101/101 file bảo vệ khớp. Chưa CV/tuning hoặc xuất model.

## Bước 6C.3 — Báo cáo Random Forest (2026-12-06)

Đã xác minh bảy artifact 6C.2; tái dựng Pipeline một lần trên train để lấy importance và tree statistics vì estimator không được lưu. Prediction validation tái dựng khớp artifact gốc (max absolute difference 0); metrics train/validation khớp trong tolerance 1e-10. Thời gian fit gốc được bảo toàn; reconstruction mất 45,145 giây và được ghi riêng. Tạo 5 CSV, 1 JSON, 10 PNG 300 DPI và thêm phần Random Forest đọc artifact vào notebook 05. Chưa đánh giá test, CV, tuning hoặc feature selection. Nhóm còn tự viết nhận định, rà soát quyết định đặc trưng và nghiệm thu học thuật. Toàn suite sau C3 đạt 297/297 test; reporting module 7/7; pip check sạch; notebook 05 chạy 12/12 code cell không lỗi; 10/10 PNG được xem trực quan; 108/108 file bảo vệ khớp.

## Bước 6C.4 — Nghiệm thu kỹ thuật và bàn giao Random Forest (2026-12-06)

Audit 23 artifact đã có (11 CSV, 2 JSON, 10 PNG) mà không huấn luyện lại; tạo manifest, 26 dòng acceptance checks, test inventory, handoff JSON và final report JSON. Kiểm tra metric/prediction, so sánh Baseline/LR, 116 importance, mapping 20 đặc trưng, 100 cây, temporal boundaries, feature register, notebook và mã nguồn. Tất cả 23 artifact đầu vào đọc được, đủ schema/kích thước; validation metric được tính lại từ 3.478 prediction; không tìm thấy kết quả test.

Snapshot đầu/cuối của 129 file (101 file theo các nhóm bảo vệ đã ghi nhận, 23 artifact RF và 5 file mã/test/notebook RF) khớp SHA-256. Acceptance checks: 22 PASS, 0 FAIL, 4 PENDING. Ba mục PENDING thuộc diễn giải/feature decisions/nghiệm thu của nhóm; mục còn lại là đối chiếu lịch sử test. Academic acceptance vẫn false; handoff readiness đang PENDING cho đến khi có thể xác minh test history cũ.

Đối chiếu test: trước khi thêm test C6.4, `pytest --collect-only -q` thu được 297 mục (mốc C6.2 được báo cáo là 296); hai module RF có 16 model tests + 7 reporting tests = 23 (mốc cũ được báo cáo là 22). C6.4 thêm 4 test item, tổng suite hiện tại 301. C6.3 từng ghi “6 test mới”, nhưng không có Git repository hoặc snapshot/log collection cũ đọc được; thư mục pytest tạm của người dùng bị từ chối truy cập và không được kiểm tra để đối chiếu danh sách; mức tăng tổng thể trước C6.4 chỉ là một item. Không có bằng chứng test cũ bị xóa/làm yếu, nhưng thiếu snapshot nên không thể loại trừ tuyệt đối.

Chạy cuối: toàn suite 301 passed, 0 failed, 0 skipped; 4 acceptance tests mới passed; `pip check` sạch. Không fit lại, không đánh giá test, không CV/tuning. Ba mục PENDING học thuật và tình trạng nghiệm thu kỹ thuật có giải thích trong `random_forest_final_report.json`.

## Bước 6D.2 — Thí nghiệm Gradient Boosting ban đầu (2026-12-06)

Nhóm xác nhận trước khi chạy rằng thí nghiệm ban đầu dùng cùng 20 đặc trưng ứng viên, temporal boundaries đã lưu và chính sách clipped prediction; xác nhận này không đồng nghĩa lựa chọn đặc trưng cuối cùng. `src/gradient_boosting_reporting.py` tiền kiểm fingerprint/schema/artifact, fit một Pipeline mới đúng một lần trên 10.437 dòng train, rồi dự đoán và đánh giá train/validation; không tạo `X_test`/`y_test` và không tính metric test. Train/validation sau preprocessing lần lượt là CSR 10.437×116 và 3.478×116. Cấu hình là `GradientBoostingRegressor(loss="squared_error", learning_rate=0.1, n_estimators=100, max_depth=3, random_state=42, ...)`; `criterion` được bỏ vì deprecated/ineffective ở scikit-learn 1.9.1. Fit mất 2,579 giây; không có fit warning.

Clipped metrics: train MAE/RMSE/R² = 33,631929 / 47,783238 / 0,874491; validation = 96,251529 / 131,586164 / 0,627724. Raw metrics được giữ riêng. Validation clipped MAE cải thiện 28,225850% so với Hourly Mean và đạt mục tiêu giảm 20% đã xác định trước; so với Random Forest, MAE cao hơn 6,152634 (improvement −6,828757%), còn so với Linear Regression MAE thấp hơn 7,239121 (improvement 6,994952%). Đây là so sánh mô tả lần chạy ban đầu, không chọn mô hình cuối; Random Forest handoff vẫn PENDING.

Tạo 7 CSV và 1 JSON trong `outputs/models/gradient_boosting/`; validation predictions có 3.478 dòng. Dự đoán âm: train 315/10.437 (3,018109%), validation 19/3.478 (0,546291%). Estimator có 100 stages, 116 feature importance, tổng importance 1,0; không tạo staged metrics. Test chưa đánh giá, không CV/tuning/feature selection, `academic_acceptance=false`. Nhóm cần tự kiểm chứng, giải thích kết quả và hoàn thiện nhận định học thuật.

Kiểm tra đầu ra: 12 test tổng hợp reporting mới; toàn suite 342/342 passed, 0 failed, 0 skipped; `pip check` không phát hiện dependency lỗi. Snapshot collection ghi nhận 330 node ID cũ còn nguyên, 12 node ID mới và 0 bị xóa. Validation metrics tính lại từ file prediction và khớp; timestamp/actual khớp Baseline, Linear Regression và Random Forest. SHA-256 của 136 file được bảo vệ khớp; trong 5 file bổ sung từ 6D.1, 4 khớp và `docs/gradient_boosting.md` thay đổi theo phạm vi cập nhật tài liệu 6D.2.

## Bước 6D.1 — Module Gradient Boosting và kiểm thử synthetic (2026-12-06)

Đã rà API tree preprocessing, validation, clipping và metrics; tạo `src/gradient_boosting_model.py` với factory Pipeline, validator tái sử dụng từ Linear Regression, fit, predict/diagnostics, evaluate và entrypoint an toàn. Tree preprocessing trả CSR sparse; kiểm thử fit/predict cho thấy `GradientBoostingRegressor` scikit-learn 1.9.1 nhận trực tiếp được dạng này. `criterion` bị deprecated từ sklearn 1.9 và không còn tác dụng; factory không truyền đối số để dùng default, tránh FutureWarning. Bộ test mới có 29 pytest items synthetic. Snapshot trước/sau trong `outputs/verification/gradient_boosting_6d1_test_inventory.json` xác nhận 301 node ID cũ được giữ nguyên, thêm 29 và không mất node ID nào; toàn suite 330 passed, 0 failed/skipped. `pip check` sạch; 136/136 file bảo vệ khớp SHA-256. Không nạp dữ liệu nghiên cứu hoặc sửa handoff PENDING của Random Forest.


## Bước 6D.3 — Báo cáo Gradient Boosting (2026-12-06)

Tám artifact huấn luyện 6D.2 được bảo toàn. Reporting xác minh 3.478 validation rows, timestamp/actual/clipping/errors và tính lại validation metrics từ prediction lưu. Estimator không được xuất nên đã tái dựng Pipeline train-only ba lần: hai lượt dừng sau fit do giả định sai về thuộc tính loss_ và tên cột improvement; lượt ba hoàn tất, validation prediction khớp artifact gốc (max absolute difference 0). Không fit validation/test. Đã tạo 7 CSV báo cáo, 1 JSON và 11 PNG. Notebook 05 có 38 cell, 15/15 code cell đã chạy. Staged metrics có 200 dòng wide (100 stage × 2 split), không chọn stage.

Trước 6D.3 có 342 pytest item; thêm 4, tổng 346 passed, 0 failed/skipped. pip check sạch. 151 file bảo vệ khớp; Notebook là thay đổi được phép. PNG metadata được kiểm tra; QA trực quan bị OS từ chối. Nhóm còn 16 nhận định và quyết định đặc trưng; academic acceptance=false.

## Bước 6D.4 — Nghiệm thu kỹ thuật và bàn giao Gradient Boosting (2026-12-06)

Nghiệm thu chỉ đọc; không fit/predict, không nạp target test, không sửa 27 artifact nghiên cứu. Đã kiểm tra 27/27 artifact (14 CSV, 2 JSON, 11 PNG). Tạo manifest, acceptance checks, handoff/final report strict JSON và snapshot pytest node ID.

Có 27 checks: 24 PASS, 0 FAIL, 3 PENDING. Kiểm tra PASS gồm fingerprint, temporal split, schema/leakage, metrics, prediction alignment/errors, comparisons, generalization, importance 116/20, 100 tree rows, loss, staged metrics, reconstruction history, notebook, registers, PNG metadata, test inventory và checksum. Validation metrics tính lại từ prediction lưu và khớp 1e-10. Train metrics chỉ đối chiếu report; không tuyên bố tính lại từ train prediction artifact không tồn tại.

200 staged rows dạng wide: 100 stage × 2 split, mỗi dòng có raw và clipped metrics; stage 100 khớp artifact. Training loss cuối là loss nội bộ squared_error, không phải validation metric. Lịch sử ba lần tái dựng 6D.3 đều train-only; hai lượt lỗi tích hợp sau fit, lượt thứ ba hoàn tất. 6D.4 không tái fit.

Test inventory: 346 node ID cũ giữ nguyên, thêm 5, tổng 351 passed, 0 failed/skipped. pip check sạch. SHA-256 khớp 171 file duy nhất. Không đánh giá test.

PENDING: QA trực quan 11 PNG do OS từ chối quyền đọc; nhóm hoàn thiện 16 nhận định và 20 quyết định đặc trưng; nghiệm thu học thuật. Vì visual QA chưa xác nhận, technical acceptance và overall handoff giữ PENDING; academic_acceptance=false. Random Forest handoff vẫn PENDING. Nhóm cần tự xem biểu đồ, rà soát đặc trưng và giải thích kết quả.


## B??c 6E ? So s?nh t?ng h?p c?c ph??ng ph?p ban ??u (2026-12-06)

?? t?o b?o c?o artifact-only trong `outputs/models/comparison/`. So s?nh d?ng k?t qu? Baseline, Linear Regression, Random Forest v? Gradient Boosting ?? l?u, c?ng 10.437 m?u train v? 3.478 m?u validation. Kh?ng fit/predict l?i, kh?ng ??c target test, kh?ng ch?y CV, tuning hay feature selection. Validation metrics ???c t?nh l?i t? prediction ?? l?u v? ??i chi?u metric ngu?n; train metrics ???c l?y t? artifact metrics v? kh?ng c? train prediction ?? l?u.

Validation clipped MAE l?n l??t l? Linear Regression 103,490650; Random Forest 90,098895; Gradient Boosting 96,251529. C? ba c?i thi?n tr?n 20% so v?i Hourly Mean (134,103337) trong l?n th? ban ??u. B?ng x?p h?ng l? m? t? m?t temporal validation window, kh?ng ch?n m? h?nh cu?i c?ng. Runtime kh?ng ph?i benchmark ki?m so?t. Handoff RF/GB v? nghi?m thu h?c thu?t v?n PENDING/false. T?o 11 bi?u ??, b?ng comparison, 15 prompt nh?n ??nh, report/handoff JSON v? c?p nh?t Notebook 05 (?? ch?y 18/18 code cell). 14 test m?i ???c b? sung; snapshot tr??c/sau ???c l?u d??i `outputs/verification/model_comparison_6e_test_inventory.json`. Xem [`docs/model_comparison.md`](model_comparison.md) ?? bi?t metric, artifact, gi?i h?n v? vi?c nh?m c?n l?m.


### Ki?m ch?ng cu?i B??c 6E

Ki?m th? sau t?ch h?p: 365 passed, 0 failed, 0 skipped; 14 pytest item m?i so v?i snapshot ??u b??c, kh?ng m?t node ID n?o. To?n b? 351 node ID trong snapshot 6D.4 c?n nguy?n. `pip check`: No broken requirements found. Manifest g?m 22 artifact d? li?u/h?nh v? checksum t?ng d?ng kh?p; t?ng th? m?c c? 12 CSV (g?m manifest), 3 JSON v? 11 PNG. C?c PNG ???c m? ki?m tra tr?c quan v? metadata 300 DPI h?p l?. Notebook 05: 43 cell, 18/18 code cell ch?y, kh?ng error output; 38 cell ngu?n ban ??u kh?ng ??i. Trong 206 m?c protected snapshot, ch? Notebook 05 ??i nh? ph?m vi c?p nh?t ???c y?u c?u; c?c file c?n l?i kh?p SHA-256. Notebook kernel c?nh b?o kh?ng ghi ???c l?ch s? IPython ? profile ch? ??c, kh?ng ?nh h??ng k?t qu? th?c thi.


## Bước 7A — Kiểm soát leakage và thiết kế Temporal CV (2026-12-07)

Thiết kế kỹ thuật được tạo trên đúng 10.437 timestamp outer-train (fingerprint `e9214426e557b2696f76a13d94da75d1e30284c0a52a364b68e1dc96b1b835c1`); fold builder chỉ nhận timestamp, không đọc target. Năm expanding folds theo ngày lịch có validation windows liên tiếp 44 ngày; outer validation/test không có membership. Giờ thiếu được giữ nguyên và đếm trong summary. Manifest 6E có 22 dòng liệt kê 11 CSV và 11 PNG; ngoài manifest có 3 JSON cùng chính file manifest, tổng thư mục 26 artifact. Không có bốn artifact nội dung bị mất.

Audit 20 feature candidates ghi nguồn và availability. `is_rush_hour`/`is_nonworking_peak` tạm loại khỏi đề xuất vì cửa sổ của chúng được xem cùng thống kê target trên toàn outer-train; `day_period` là bin giờ cố định theo tài liệu, chưa có bằng chứng nó được tối ưu từ target. Không có snapshot evidence cũ để so sánh định lượng. Thời tiết tương lai cần forecast/scenario. Schema 18 feature là proposal, không phải quyết định cuối.

Gap=0 được lưu như đề xuất tạm, đang PENDING vì contract 24 giờ chưa chốt thời điểm nhãn khả dụng và rolling/fixed forecast origin. Chưa chạy model CV, baseline CV, fit/predict mô hình hay tính metric. `cv_execution_completed=false`, `tuning_completed=false`, `test_evaluated=false`, `academic_acceptance=false`. Notebook 06 chỉ đọc artifact thiết kế. 19 test mới: 19/19 passed; toàn suite 384/384 passed, 0 failed/skipped; 365 node ID trước đó được giữ nguyên. `pip check` không lỗi. Notebook 06 chạy 5/5 code cell, không có error output; ba PNG đã mở kiểm tra trực quan. SHA-256 206/206 file bảo vệ khớp. Một lượt pytest ban đầu lỗi setup do log đặt trong chính basetemp; chuyển log ra ngoài và chạy lại thành công. Nhóm cần rà soát schema, gap, weather availability, metric aggregation và tự viết nhận định.

## Bước 7A.1 — Chốt contract và bàn giao 7B (2026-12-07)

Nhóm xác nhận dùng schema 18 candidate features cho CV/tuning; hai peak flags vẫn tạm loại do lựa chọn ngưỡng dựa trên `cnt` toàn outer-train. Đây không phải feature selection cuối, không đổi schema 20 của Bước 6, không đổi Feature Decision Register và không xóa các trạng thái evidence changed. `day_period` được xác nhận là quy tắc cố định 00–05/06–11/12–17/18–23. Không có snapshot evidence cũ để đối chiếu toàn bộ lịch sử lựa chọn.

Nhóm xác nhận gap=0 theo giả định nghiên cứu target của giờ đã hoàn tất có sẵn tại forecast origin, không có thêm độ trễ công bố; giả định này chưa được xác minh với nhà cung cấp. Forecast origin là 00:00 mỗi ngày validation, mỗi origin phát hành 24 dự đoán theo giờ. Giờ target thiếu không được điền hoặc chấm điểm. Weather quan sát chỉ dùng trong hồi cứu, không được xem như weather forecast.

Artifact xác nhận mới nằm trong `outputs/cross_validation/`: `cv_policy_confirmation.json`, `cv_feature_schema_confirmed.json`, `temporal_cv_contract_confirmed.json`, `temporal_cv_confirmation_checks.csv`, `step7b_handoff_confirmed.json`. Baseline CV hồi cứu trên outer-train sẵn sàng về kỹ thuật (`ready_for_baseline_cv=true`); từng baseline phải fit riêng trên fold-train. Chưa chạy Baseline CV, CV mô hình, fit/predict hoặc tính metric. `ready_for_model_cv=false` vì nguồn forecast/scenario weather vận hành chưa được xác minh. Random Forest/Gradient Boosting handoff vẫn PENDING; `academic_acceptance=false`.

Kiểm tra lại 5 fold từ summary và membership: validation lần lượt 1.040, 1.055, 1.055, 1.050, 1.051 hàng; 220 ngày, 5.280 giờ dự kiến, 5.251 giờ quan sát và 29 giờ thiếu. Gap tại cả 5 ranh giới bằng 0; timestamp membership chỉ nằm trong outer-train. Fingerprint dataset tính trực tiếp khớp contract 7A và handoff các bước trước. 7A artifacts được giữ nguyên. Test mới: 18 pytest items; toàn suite: 402 passed, 0 failed, 0 skipped; 384 node ID cũ được giữ nguyên. `pip check` sạch. Có một bất nhất ghi nhận để rà soát: trường `forecast_time_availability` trong audit cũ nói peak flags cần weather forecast, dù công thức của chúng chỉ dùng lịch/giờ; audit 7A không bị sửa và hai flags vẫn bị loại khỏi CV. Xem [`docs/temporal_cross_validation.md`](temporal_cross_validation.md).

## B??c 7B ? Temporal Cross Validation cho ba Baseline (2026-12-07)

Ho?n th?nh k? thu?t Baseline CV tr?n ??ng membership n?m fold ?? x?c nh?n, ch? v?i outer-train. L?n ch?y th?nh c?ng fit 15 Baseline, t?o 15 fold metric rows v? 15,753 OOF rows; 13 integrity checks PASS. Mean fold MAE x?p h?ng t? th?p ??n cao: hour_workingday_mean, hourly_mean, global_mean. Chi ti?t metrics l?y t? `outputs/cross_validation/baselines/baseline_cv_summary_metrics.csv`. C? 29 gi? thi?u trong 5.280 gi? l?ch d? ki?n; kh?ng n?i suy.

Execution log ghi 3 l?n th? v? t?ng 30 fit calls; l?n th?nh c?ng c? 15 fit. M?t l?n l?i sau 15 fit kh?ng xu?t k?t qu? ?? ???c ghi r?. Notebook 06 b? sung ph?n artifact-only; c?c source cell 7A ???c gi? nguy?n. Test suite sau b??c n?y, pip check v? SHA-256 ???c ghi trong b?o c?o ho?n t?t. Ch?a ch?y Linear Regression/RF/GB CV, tuning, test evaluation ho?c ch?n m? h?nh. `academic_acceptance=false`, `ready_for_ml_cv=false`.

### Ki?m tra ho?n t?t (2026-12-07)

To?n b? suite: 423 passed, 0 failed, 0 skipped; 21 pytest item m?i, gi? nguy?n 402 node ID tr??c b??c v? kh?ng c? node ID b? m?t. `pip check` s?ch. Notebook 06 ch?y 10/10 code cell tr?n `.venv`, kh?ng error; 12 source cell c? ???c b?o to?n. T?m PNG ???c xem tr?n contact sheet ?? r? b? c?c. SHA-256: 229/229 file b?o v? kh?p. Nh?t k? fit c? 3 attempt v? 30 fit calls t?ch l?y, trong ?? l?n ch?y th?nh c?ng c? 15.

## B??c 7C.1 ? Pipeline Temporal CV 18 ??c tr?ng (2026-12-07)

?? th?m `src/cv_feature_engineering.py`, `src/cv_preprocessing_pipeline.py` v? `src/linear_regression_cv.py`. ??y l? pipeline CV ri?ng; schema B??c 6 v? factory 20 ??c tr?ng kh?ng b? thay ??i. Transformer t?o 11 raw + 7 derived features, b? hai peak flags, encoder/scaler ???c fit theo d? li?u train m? caller truy?n v?o. Synthetic validation ??t 23/23 check; chi ti?t v? gi?i h?n xem [`docs/cv_preprocessing_pipeline.md`](docs/cv_preprocessing_pipeline.md). B??c n?y kh?ng n?p dataset nghi?n c?u, kh?ng ch?y CV nghi?n c?u, kh?ng ??nh gi? test ho?c tuning. Handoff 7B `ready_for_ml_cv=false` ???c gi? nguy?n; readiness h?i c?u ri?ng c? trong `outputs/cross_validation/pipeline/step7c2_handoff.json`, nghi?m thu h?c thu?t v?n false.

### Ki?m tra cu?i B??c 7C.1 (2026-12-07)

- 23/23 ki?m tra synthetic PASS; 4 d?ng diagnostics, m?i pipeline bi?n ??i 18 c?t engineered sang ma tr?n CSR float64 3?41 trong fixture n?y. K?ch th??c transformed l? ph? thu?c category, kh?ng ph?i y?u c?u c? ??nh.
- To?n suite: 457 passed, 0 failed, 0 skipped; 34 pytest item m?i, 423 node ID c? ???c gi? nguy?n, 0 node ID b? m?t.
- `pip check`: `No broken requirements found.` SHA-256: 312/312 file b?o v? kh?p.
- Kh?ng t?i dataset nghi?n c?u, kh?ng ch?y CV/metric ML nghi?n c?u, kh?ng ??nh gi? test. `ready_for_retrospective_linear_cv=true` ch? l? readiness k? thu?t ri?ng; `ready_for_operational_forecast=false`, h? s? 7B `ready_for_ml_cv=false`, `academic_acceptance=false`.

## B??c 7C.2 ? Temporal CV cho Linear Regression (2026-12-07)

?? ho?n t?t retrospective CV tr?n ??ng 5 fold membership, fit 5 pipeline ??c l?p ch? b?ng fold train, t?o 5.251 OOF predictions v? 54/54 integrity checks PASS. Clipped mean-fold MAE 53.520949, pooled OOF MAE 53.515299; c?i thi?n kho?ng 15.1% so v?i Hourly Mean, ch?a ??t m?c ti?u 20%, v? ch?a v??t Hour ? Workingday Mean. C? 14 pytest item m?i; to?n suite 471 passed, 0 failed/skipped; 457 node ID c? ???c gi?, pip check s?ch, 387/387 file b?o v? gi? nguy?n SHA-256. L?n ch?y l?i ban ??u (1 fit/1 predict) ???c gi? trong log; attempt ho?n t?t d?ng 5 fit/5 predict, t?ng c?ng 6 fit/6 predict across attempts. Kh?ng d?ng outer validation/test, kh?ng tuning hay l?a ch?n m? h?nh. Ch?a nghi?m thu h?c thu?t; xem [`docs/linear_regression_cv.md`](linear_regression_cv.md).

### Bước 7C.3 — Báo cáo Linear Regression Temporal CV

Đã bổ sung 8 CSV phân tích, 12 PNG và hai hồ sơ JSON (`linear_cv_report.json`, `step7c4_handoff.json`) dựa trên 17 artifact nguồn 7C.2. OOF metrics được tính lại theo fold và pooled; baseline OOF cũng được đối chiếu với summary. Không fit/predict lại, không đọc outer validation/test. Notebook 06 chạy 17/17 code cell bằng `.venv`; source 24 cell trước đó khớp snapshot. Reporting checks: 70 PASS, 0 FAIL, 0 PENDING sau khi xem trực tiếp cả 12 biểu đồ. Toàn suite đạt 477 passed; 471 node ID cũ được giữ, thêm 6; `pip check` sạch. Academic acceptance=false; handoff chỉ sẵn sàng cho rà soát kỹ thuật bước kế tiếp, không phải nghiệm thu học thuật.

Bước 7C.3 SHA-256: 403/404 file bảo vệ khớp; Notebook 06 là thay đổi duy nhất trong phạm vi, các source cell cũ được bảo toàn; không có file thiếu hoặc thay đổi ngoài phạm vi.

### Bước 7C.4 — Nghiệm thu và bàn giao Linear Regression Temporal CV (2026-12-07)

Nghiệm thu chỉ đọc 40 artifact nguồn (23 CSV, 5 JSON, 12 PNG). Manifest ghi 40 dòng; 19 acceptance checks PASS, 0 FAIL, 1 PENDING cho nghiệm thu học thuật. OOF metrics được tính lại từ 5.251 dòng, đối chiếu fold/pooled raw và clipped với `rtol=atol=1e-10`; fold membership, baseline alignment, clipping/error consistency, 560 coefficient rows, 70 reporting checks và evidence preprocessing đều đạt. QA trực quan 12 PNG được tái sử dụng do checksum ảnh khớp snapshot artifact đã xem ở 7C.3. Notebook 06 không đổi: 36 cell, 17 code cell, không error output, 24 source cell cũ còn nguyên.

Toàn suite: 484 passed, 0 failed, 0 skipped; 7 test item mới, giữ đủ 477 node ID cũ. `pip check` sạch. Snapshot bảo vệ 427 đường dẫn (hợp nhất 404 file 7C.3 và 40 artifact nguồn, loại trùng); thay đổi tài liệu được phép được ghi riêng, các artifact nghiên cứu giữ nguyên. Không refit/predict, không chạy lại CV, không dùng outer validation/test. Technical acceptance đạt; operational readiness=false, academic acceptance=false. Handoff 7D có `ready_for_random_forest_cv_preparation=true` nhưng `ready_for_random_forest_cv_execution=false`. Nhóm còn phải tự hoàn thiện nhận định và các xác nhận học thuật/vận hành.
# Bước 7D.1 — chuẩn bị Random Forest Temporal CV (2026-12-07)

Đã xây dựng module Random Forest CV riêng dùng preprocessing 18 đặc trưng theo fold, thêm fit/predict/evaluate, positional adapter cho membership đã chốt và proposal tuning. Synthetic fixtures xác minh pipeline; chưa nạp hoặc fit/predict dữ liệu nghiên cứu, chưa chạy CV/tuning, chưa dùng outer validation/test. Xem `docs/random_forest_cv.md` và các artifact trong `outputs/cross_validation/random_forest/preparation/`.

Readiness kỹ thuật cho reference CV được ghi riêng trong `step7d2_handoff.json`; `research_execution_authorized=false`, tuning chưa được duyệt, `academic_acceptance=false`. Thông tin metric tham chiếu được đọc từ artifact Baseline CV và Linear Regression CV hiện có. Nhóm vẫn cần rà soát proposal, giới hạn weather quan sát và giả định label availability; chưa chọn mô hình cuối.

Kiểm tra kết thúc: 32/32 synthetic checks PASS; 11 test mới PASS; toàn suite 495 passed, 0 failed, 0 skipped. Snapshot xác nhận 484/484 node ID cũ còn nguyên và thêm 11 node mới. `pip check` không có lỗi; 438/438 SHA-256 bảo vệ khớp. Lệnh mặc định không fit; lệnh synthetic dùng fixture nhỏ; research fit/predict, CV và tuning đều bằng 0.

## B??c 7D.2 ? Random Forest reference Temporal CV (2026-12-07)

?? ho?n th?nh reference CV tr?n ??ng 5 fold ?? ??ng b?ng, ch? outer-train. M?t l?n ch?y th?nh c?ng g?m 5 research fits v? 5 validation predicts, m?i fold m?t pipeline m?i theo c?u h?nh tham chi?u 100 c?y (seed 42, `n_jobs=2`). C? 5.251 OOF rows; 29 gi? thi?u t? nhi?n kh?ng ???c n?i suy. Clipped v? raw tr?ng nhau, kh?ng c? d? ?o?n ?m. Mean-fold MAE 48.192181 (population SD 15.9321459), RMSE 72.596920, R? 0.684190; pooled OOF MAE 48.216571, RMSE 75.328963, R? 0.704076. M?c gi?m MAE so v?i Hourly Mean l? 23.5865% theo mean-fold v? 23.5185% theo pooled OOF; m?c ti?u 20% ??t trong CV n?y. So v?i Baseline m?nh nh?t (Hour ? Workingday Mean), mean-fold MAE th?p h?n kho?ng 1.482%; so v?i Linear Regression CV th?p h?n kho?ng 9.9564%. C?c s? n?y ch? m? t? c?c fold ?? x?c nh?n, kh?ng ch?n m? h?nh cu?i.

C? 29 integrity checks PASS, 0 FAIL; 560 transformed importance rows, 90 grouped rows, 500 tree records. Runtime: t?ng fit 188.803 s, predict 0.668 s, t?ng 192.419 s. 5 test item m?i; t?ng suite v? hash ghi ? ph?n ki?m tra cu?i sau khi ch?y. Kh?ng tuning, kh?ng outer validation/test, kh?ng CV Gradient Boosting. Tuning ch?a ???c duy?t; operational readiness=false; academic acceptance=false. Chi ti?t artifact v? gi?i h?n xem `outputs/cross_validation/random_forest/reference/` v? `docs/random_forest_cv.md`.

Ki?m tra cu?i 7D.2: 500/500 pytest passed, 0 failed/skipped; 5 item m?i, 495 node ID tr??c ?? ???c gi? nguy?n. `pip check` s?ch. Snapshot 454 protected paths: 449 hash kh?ng ??i, 5 thay ??i ch? l? t?i li?u ???c cho ph?p, 0 ???ng d?n thi?u/ngo?i ph?m vi. Chi ti?t: `outputs/verification/random_forest_cv_7d2_test_inventory.json` v? hai snapshot SHA-256 7D.2.

## B??c 7D.3 ? Random Forest hyperparameter tuning (2026-12-07)

Nh?m ?? cho ph?p th?c hi?n ??ng 20 candidate ?? ?? xu?t ? 5 folds ?? kh?a, ch? tr?n outer-train v? schema CV 18 ??c tr?ng. D?ng v?ng l?p candidate-fold tu?n t?, `random_state=42`, estimator `n_jobs=2`, clipping `max(0, raw)`, primary metric l? clipped mean-fold MAE kh?ng tr?ng s?; population SD d?ng `ddof=0`, pooled OOF metrics l? b? sung. Kh?ng d?ng outer validation ho?c test.

C? 20 candidate ho?n th?nh 5 fold (100 evaluation th?nh c?ng; 100 fit v? 100 predict trong l?n ch?y nghi?n c?u th?nh c?ng). C? m?t fit/predict attempt candidate `rf_cv_001`/fold 1 b? l?i sau predict khi tr?ch xu?t diagnostics c?y; l?i ???c ghi, s?a c?ch ??c `estimators_` d?ng list v? fold ?? ???c ch?y l?i m?t l?n. T?ng cumulative fit/predict calls l? 101, g?m 100 k?t qu? h?p l? v? m?t attempt l?i. Hai l?i ? b??c t?ng h?p b?o c?o sau tuning (t?n kh?a metric v? g?i `to_dict` tr?n dict) ???c s?a b?ng c?ch resume t? 100 checkpoint h?p l?; kh?ng fit/predict th?m. Checkpoints ???c ??c l?i trong c?c l?n d?ng report v? checksum/fingerprint ???c x?c minh.

Candidate t?t nh?t theo ti?u ch? ?? kh?a l? `rf_cv_017`: 100 c?y, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=0.5`. Clipped mean-fold MAE 47.440637, population SD 16.231131, pooled OOF MAE/RMSE/R? l?n l??t 47.461034/74.337188/0.711817. Candidate n?y th?p h?n RF Reference mean-fold MAE 1.5595%, th?p h?n Hour ? Workingday Mean 3.0181%, v? ??t ng??ng gi?m 20% so v?i Hourly Mean theo c? mean-fold l?n pooled OOF. SD MAE h?i cao h?n Reference (16.231131 so v?i 15.932146). ??y l? l?a ch?n hyperparameter trong CV, kh?ng ph?i k?t qu? ??nh gi? ??c l?p ho?c m? h?nh cu?i.

T?o 15 CSV, 6 JSON, 100 JSON checkpoint v? h? s? handoff 7D.4. 46/46 artifact checks PASS; 517 pytest passed (17 item m?i, gi? nguy?n 500 node ID c?), `pip check` s?ch. Snapshot SHA-256: 478/478 file ngo?i ph?m vi kh?ng ??i tr??c c?p nh?t t?i li?u; snapshot sau c?ng ???c l?u ri?ng. `ready_for_random_forest_tuning_reporting=true`; outer validation/test, refit cu?i, tuning ti?p v? nghi?m thu h?c thu?t ??u ch?a th?c hi?n. Xem `docs/random_forest_tuning.md`.

## Cập nhật Bước 7D.4 — 2026-12-07

Đã hoàn thiện reporting-only cho Random Forest Temporal CV: 20 candidate, 100 candidate-fold evaluations và 100 checkpoint được tổng hợp từ artifact đã lưu; không fit/predict mới, không dùng outer validation/test. Đã tạo 16 CSV, `random_forest_cv_report.json`, 20 biểu đồ và bổ sung Notebook 06. Linear Regression đối chiếu dùng clipped metrics. Timestamp OOF và ngày fold trong tuning artifacts bị serialize sai; báo cáo khôi phục metadata trong bộ nhớ qua fold membership/Reference fold boundaries, không sửa nguồn. Handoff 7D.5 được tạo để review kỹ thuật nếu toàn bộ test/hash đạt. Academic acceptance=false; chưa chọn mô hình cuối; chưa bắt đầu Gradient Boosting CV. Chi tiết tại `docs/random_forest_cv_reporting.md`.

## X?c minh k?t th?c B??c 7D.4

Run All Notebook 06 ?? th?c thi 23/23 code cell b?ng interpreter `.venv\Scripts\python.exe`, kh?ng c? error output; 36 cell ngu?n c? ???c gi? nguy?n. To?n suite pytest thu th?p v? passed 524/524, 0 failed, 0 skipped; 7 node ID m?i, gi? nguy?n to?n b? 517 node ID t? snapshot 7D.3. `pip check` kh?ng ph?t hi?n dependency l?i. SHA-256 tr?n 627 ???ng d?n b?o v?: 621 kh?ng ??i, 6 thay ??i n?m trong danh s?ch t?i li?u/Notebook ???c ph?p, 0 file thi?u v? 0 thay ??i ngo?i ph?m vi.

Bi?u ?? x?p h?ng ?ng vi?n ?? ???c m? xem l?i sau khi chuy?n legend ra ngo?i v?ng d? li?u; c?c h?nh c?n l?i ???c ki?m tra qua contact sheet. ??y l? x?c minh k? thu?t, kh?ng ph?i nghi?m thu h?c thu?t. `academic_acceptance=false`; ch?a d?ng outer validation/test, ch?a refit m? h?nh cu?i v? ch?a ch?y Gradient Boosting CV.

## K?t qu? nghi?m thu k? thu?t 7D.5

?? x?c minh 86 artifact t?ng h?p (9 preparation, 18 reference, 21 tuning summary, 38 reporting) v? 186 file v?t l? t?nh c? 100 checkpoint. L?i timestamp b?t ngu?n t? `pd.Timestamp(int)` di?n gi?i positional `RangeIndex` th?nh nanosecond k? t? epoch; fold boundary c?ng t?ng l?u row position. Acceptance kh?i ph?c metadata ri?ng trong b? nh?/artifact acceptance qua `(fold_id, row_identifier)` ??i chi?u ch?nh x?c membership c? th? t?, sau ?? ??i chi?u actual v?i Reference. To?n b? 100 checkpoint v? 105.020 OOF rows (bao g?m 5.251 d?ng c?a `rf_cv_017`) kh?p row identity, actual, prediction v? sai s?; artifact ngu?n kh?ng b? s?a.

T?o acceptance manifest, checks, timestamp alignment audit, recovery report, final report v? handoff. 20 PNG ?? ???c xem qua contact sheet; 10 h?nh quan tr?ng c?ng ???c m? ri?ng. Notebook 06 kh?ng ??i n?n t?i s? d?ng b?ng ch?ng 23/23 code cells th?nh c?ng. Regression tests timestamp d?ng fixture synthetic. Full suite: 532 passed, 0 failed, 0 skipped; 8 item m?i, b?o to?n 524 node ID c?. `pip check` s?ch. Handoff ch? cho ph?p chu?n b? Gradient Boosting CV khi ki?m tra k? thu?t v? SHA ??t; kh?ng cho ph?p ch?y CV/tuning. `academic_acceptance=false`; kh?ng d?ng outer validation/test, kh?ng refit v? kh?ng fit/predict nghi?n c?u trong 7D.5.

C?c gi?i h?n c?n l?i: candidate selection tr?n c?ng CV folds c? selection bias; weather l? quan s?t l?ch s?; gap=0 ph? thu?c gi? ??nh label availability c?a nh?m; schema 18 ??c tr?ng ch?a ph?i feature selection cu?i; tuned feature importance kh?ng c? do kh?ng refit; ch?a c? nghi?m thu h?c thu?t ho?c operational readiness.

### Bước 7E.1 — chuẩn bị Gradient Boosting Temporal CV

Đã tạo pipeline CV 18 đặc trưng, serialization/checkpoint safeguards, search space 1.944 cấu hình và proposal 30 candidate có reference, seed 42. Chỉ chạy hai synthetic fit/predict fixtures; nghiên cứu CV/tuning vẫn chưa chạy và chưa được cấp phép. Handoff 7E.2 ghi readiness cho reference CV hồi cứu nhưng `research_execution_authorized=false`, tuning proposal chưa được phê duyệt, `academic_acceptance=false`. Xem `docs/gradient_boosting_cv.md`.

Kết quả kiểm chứng 7E.1: 553 pytest passed, 0 failed/skipped; 21 node ID mới, giữ đủ 532 node ID cũ. `pip check` sạch. Trong 684 đường dẫn bảo vệ, 680 không đổi; 4 thay đổi tài liệu được phép; không thiếu file hoặc thay đổi ngoài phạm vi. Handoff chỉ cho phép chuẩn bị reference CV hồi cứu, không cho phép thực thi nghiên cứu/tuning; `academic_acceptance=false`.

## B??c 7E.2 ? Gradient Boosting Reference Temporal CV (2026-12-07)

?? ch?y 5 fold x?c nh?n tr?n 10.437 d?ng outer-train, t?o 5.251 OOF rows v? 5 checkpoint. M?i fold d?ng Pipeline m?i; transformed dimensions l?n l??t 109, 110, 113, 114, 114. Clipped mean-fold MAE=50.175686 (population SD=11.600467), pooled OOF MAE/RMSE/R?=50.189490/74.119654/0.713501. M?c ti?u gi?m 20% so v?i Hourly Mean ??t ? mean-fold v? pooled OOF. Ch?a tuning, ch?a d?ng outer validation/test, ch?a ch?n ho?c refit m? h?nh cu?i; `academic_acceptance=false`. 560 d?ng feature importance, 90 d?ng grouped importance, 500 d?ng tree diagnostics v? 500 d?ng training-loss n?i b? ???c l?u c?ng b?o c?o/handoff.

To?n suite ??t 560 passed, 0 failed/skipped; b?o to?n 553 node ID c? v? th?m 7 node ID. `pip check` s?ch. N?m checkpoint v? OOF ???c ??i chi?u l?i v?i membership, timestamp, actual v? c?c artifact Baseline/LR/RF. Fit/predict research th?nh c?ng: 5/5; tr??c ?? c? m?t l?n g?i helper d?ng ? ki?m tra tham s? tr??c khi estimator fit (0 fit, 0 predict), ???c ghi trong failed-attempt artifact. L?n ch?y ho?n t?t ??u ti?n tr? l?i sau khi ghi artifact do t?n b? ??m ? th?ng b?o cu?i; ?? s?a th?ng b?o v? ch? t?i t?ng h?p comparison t? OOF ?? l?u, kh?ng fit/predict l?i. Protected SHA snapshot g?m 704 file. Xem `docs/gradient_boosting_cv.md` v? c?c h? s? `outputs/cross_validation/gradient_boosting/reference/`.

### B??c 7E.3 ? Gradient Boosting tuning (2026-12-07)

Ho?n th?nh 150 logical evaluations theo proposal c? ??nh (30 ? 5): 5 Reference checkpoint reuse v? 145 research fit/predict m?i; kh?ng c? research fit th?t b?i. OOF c? 157.530 d?ng. Best searched candidate `gb_cv_023`, mean fold clipped MAE 47.476564, population SD 18.429065, pooled OOF MAE 47.494672. 18/30 candidate ??t m?c ti?u gi?m 20% so v?i Hourly Mean theo c? mean-fold v? pooled. 37 integrity checks PASS. To?n suite: 566 passed, 0 failed/skipped; 560 node ID c? ???c gi?; `pip check` s?ch. C? l?i t?ng h?p sau fit v? l?i Windows khi c?p nh?t execution log; ?? x? l? b?ng checkpoint-only rebuild, kh?ng ph?t sinh fit/predict th?m. Handoff 7E.4 s?n s?ng cho reporting; academic acceptance, operational readiness v? final model selection v?n false. Chi ti?t: `docs/gradient_boosting_tuning.md`.
Protected SHA-256: 760/760 ???ng d?n c? m?t; 755 kh?ng ??i v? 5 t?i li?u trong ph?m vi ???c c?p nh?t; 0 thi?u/ngo?i ph?m vi. Snapshot t?i `outputs/verification/gradient_boosting_cv_7e3_protected_sha256_*.json`.


## B??c 7E.4 ? B?o c?o Gradient Boosting CV

B?o c?o ???c t?ng h?p t? OOF, checkpoint v? c?c h? s? ?? l?u ? 7E.2?7E.3; b??c n?y kh?ng fit ho?c predict l?i m? h?nh. K?t qu? c? 30 candidate, 157.530 OOF rows, 18 b?ng CSV ph?n t?ch, 2 CSV manifest v? 18 bi?u ?? PNG 300 DPI. `gb_cv_023` ??ng ??u theo mean-fold clipped MAE 47,476564 rides/hour; kho?ng c?ch t?i candidate th? hai l? 0,059758. ??y l? best searched candidate tr?n c?ng n?m fold, kh?ng ph?i m? h?nh cu?i. T?m ph??ng ph?p ???c ??i chi?u tr?n 5.251 quan s?t OOF.

Notebook 06 c? 54 cell (28 code cells), ch?y th?nh c?ng 28/28 b?ng project `.venv`; 48 cell ngu?n tr??c ?? ???c gi? nguy?n. Full suite: 571 passed, 0 failed, 0 skipped; 5 node ID m?i v? to?n b? 566 node ID c? ???c gi?. `pip check` s?ch. Chi ti?t ? `outputs/cross_validation/gradient_boosting/reporting/` v? snapshot trong `outputs/verification/gradient_boosting_cv_7e4_*`. Kh?ng d?ng outer validation/test; `academic_acceptance=false`.

## Bước 7E.5 — Technical acceptance Gradient Boosting CV
Đã tạo acceptance module/tests và hồ sơ kiểm tra dựa trên artifact đã lưu. Có 53 PASS và 1 FAIL. OOF, metrics, ranking, checkpoint/reuse, timestamp và hình ảnh đã được kiểm tra; không phát sinh research fit/predict và không chạy lại Notebook 06. Technical acceptance=false vì report 7E.4 ghi `logical_evaluations=300` thay vì 150; 300 là số raw/clipped metric rows. Handoff 7F readiness=false; academic acceptance=false. Xem `docs/gradient_boosting_cv_acceptance.md`.


### B??c 7E.5.1 ? s?a reporting accounting v? nghi?m thu l?i (2026-12-07)

?? x?c minh nguy?n nh?n trong `src/gradient_boosting_cv_reporting.py`: `logical_evaluations` l?y `len(fold)`, t?c s? 300 metric rows thay v? 150 c?p candidate-fold. Validator m?i ??i chi?u t?p candidate v?i proposal ??ng b?ng, fold v?i confirmed fold summary, hai prediction variants, uniqueness/coverage v? completed execution log tr??c khi ??m. Metadata-only refresh hi?u ch?nh report, execution audit, checks, manifest v? handoff; kh?ng d?ng l?i bi?u ??, kh?ng fit/predict nghi?n c?u. Nghi?m thu l?i c? 56 PASS, 0 FAIL, 1 PENDING v? li?n k?t ch?nh x?c c?a `.tmp`; 7F handoff technical readiness=true, c?c c? outer validation/test/final selection/academic acceptance v?n false. 595/595 test passed; 585 node ID c? ???c gi?, 10 node ID m?i; `pip check` s?ch. L?ch s? 7E.5 ban ??u (53 PASS, 1 FAIL) v? b?n g?c h? s? ?? l?u trong `outputs/cross_validation/gradient_boosting/corrections/7e5_1/`. Kh?ng th?c hi?n B??c 7F.


## B??c 7F.1 ? Chu?n b? so s?nh v? l?a ch?n m? h?nh

?? t?ng h?p t?m ph??ng ph?p t? CV artifacts l?u s?n, d?ng RF tuned OOF ?? kh?i ph?c v? GB tuned reporting canonical sau ??nh ch?nh 7E.5.1. ?? t?o policy proposal, k? ho?ch outer validation, h?p ??ng prediction, test protection v? decision register. Kh?ng th?c hi?n fit/predict nghi?n c?u, kh?ng truy c?p target validation/test, kh?ng ch?y l?i CV/tuning, kh?ng ch?n m? h?nh cu?i. Vi?c ph? duy?t eligibility/policy, di?n gi?i v? nghi?m thu h?c thu?t c?n do nh?m th?c hi?n. Xem `docs/final_model_selection.md`; handoff 7F.2 v?n kh?a research execution v? outer validation.

Ki?m th? 7F.1: 610 passed, 0 failed, 0 skipped; 15 node ID m?i, 595 node ID c? gi? nguy?n. `pip check` s?ch. Preparation checks: 8 PASS, 0 FAIL, 3 PENDING h?c thu?t/nh?m. Trong 1.002 ???ng d?n k? th?a, 998 hash kh?ng ??i, b?n thay ??i l? t?i li?u ???c ph?p; kh?ng thi?u file ho?c c? thay ??i ngo?i ph?m vi.

## B??c 7F.2 ? Chu?n b? pipeline outer validation (2026-12-07)

?? x?c minh t?m factory m? h?nh/baseline t? registry 7F.1, b? sung guard fail-closed cho research execution, ki?m tra prediction/clipping/metrics v? checkpoint round-trip tr?n fixture synthetic. Fixture c? 96 d?ng train v? 48 d?ng validation; l?n ch?y synthetic ??u t?o 8 checkpoint sau 8 synthetic fit v? 8 synthetic predict. L??t resume ki?m tra checkpoint h?p l? kh?ng fit/predict l?i. Regression tests m?i: 13; full suite: 623 passed, 0 failed, 0 skipped; 610 node ID c? ???c b?o to?n; `pip check` s?ch. Kh?ng n?p dataset nghi?n c?u, kh?ng truy c?p target outer validation/test, kh?ng ch?y CV/tuning, kh?ng ch?n ho?c refit m? h?nh.

K?t qu? n?y ch? l? chu?n b? k? thu?t. `research_execution_authorized=false`, `ready_for_outer_validation_execution=false`, `final_model_selected=false`, `test_evaluated=false`, `academic_acceptance=false`. Handoff `outputs/model_selection/pipeline_preparation/step7f3_handoff.json`; inventory test v? SHA-256 t?i `outputs/verification/final_model_selection_7f2_*`; xem [docs/outer_validation_evaluation.md](outer_validation_evaluation.md).


## B??c 7F.3 ? Outer validation evaluation

?? ho?n th?nh k? thu?t ??nh gi? 8 ph??ng ph?p tr?n 10.437 outer-train v? 3.478 outer-validation rows; 8 checkpoint, 27.824 prediction identities, 16 metric rows; 16/16 integrity checks PASS. T?ng c?ng 9 fit/9 predict calls, g?m m?t attempt Linear Regression l?i diagnostics v? m?t retry b? sung ???c c?p ph?p t?i 7F.3.1. Kh?ng ??c target test, kh?ng tuning, kh?ng ch?n m? h?nh cu?i ho?c refit. Handoff 7F.4 ???c t?o v?i `ready_for_final_model_selection=true`, nh?ng `final_model_selected=false`, `test_evaluated=false`, `academic_acceptance=false`. K?t qu? chi ti?t: [docs/outer_validation_evaluation.md](outer_validation_evaluation.md).


## B??c 7F.4 ? Final Model Comparison and Configuration Lock (2026-12-07)

?? t?ng h?p artifact outer validation c?a t?m ph??ng ph?p v? kh?a c?u h?nh Random Forest Reference theo policy MAE clipped ?? x?c nh?n (90.4028366878; runner-up RF Tuned 90.4527034215). C? 27.824 prediction identities, 16 metric rows raw/clipped; metric recomputation sai kh?c t?i ?a 0. Kh?ng ph?t sinh research fit/predict m?i, kh?ng ??c test target, kh?ng refit. T?o 20 bi?u ?? v? c?p nh?t Notebook 06; notebook ch?y 34/34 code cells. To?n suite 663 passed, 0 failed, 0 skipped; `pip check` s?ch. Outer validation t?ng ???c d?ng ? B??c 6; ch?a ??nh gi? test, academic acceptance=false. Xem `docs/final_model_selection_reporting.md`.


## B??c 7F.5 ? Nghi?m thu k? thu?t v? b?n giao (2026-12-08)

?? ki?m tra read-only h? s? l?a ch?n cu?i: 14 PASS, 0 FAIL, 2 PENDING kh?ng ch?n (review h?c thu?t v? provenance file `.tmp` GB). T?m checkpoint, 27.824 outer-validation prediction identities v? 16 raw/clipped metric rows ???c ??i chi?u; metric recomputation sai kh?c l?n nh?t 0. Selection policy v? configuration lock kh?p, winner theo policy ?? x?c nh?n l? Random Forest Reference. L?ch s? 9 fit/9 predict c?a 7F.3 n?m trong supplement budget; B??c 7F.5 kh?ng th?c hi?n research fit/predict. 7G ch? ???c chu?n b?; refit/test execution ch?a ???c c?p quy?n. `academic_acceptance=false`. H? s?: `outputs/model_selection/acceptance/`; t?i li?u: [final_model_selection_acceptance.md](final_model_selection_acceptance.md).


Ki?m tra cu?i: full suite 688 passed, 0 failed, 0 skipped; 25 pytest item m?i, gi? nguy?n ?? 663 node ID tr??c 7F.5. `pip check`: No broken requirements found. Snapshot SHA-256: 1.126 ???ng d?n c?; 1.122 kh?ng ??i, 4 thay ??i t?i li?u trong ph?m vi cho ph?p, 0 thi?u, 0 thay ??i ngo?i ph?m vi. Kh?ng ph?t sinh research fit/predict.

## Bước 7G.1 — Chuẩn bị protocol refit và Test

Đã kiểm tra handoff 7F.5, configuration lock, schema và split metadata; tạo protocol đề xuất cho registry bốn phương pháp, metrics, ngân sách, checkpoint, timestamp serialization và hai authorization độc lập. Đây chưa phải refit hoặc Test evaluation: 0 research fit/predict, không parse target Test, không xuất fitted model. Các quyết định proposal và academic review vẫn chờ nhóm; authorization và `academic_acceptance` giữ false. Synthetic tests: 38 passed; toàn suite: 726 passed, 0 failed, 0 skipped; 688 node ID cũ được giữ nguyên. `pip check` sạch. Chi tiết SHA-256 tại verification artifacts của 7G.1. Xem `docs/final_refit_and_test_protocol.md`.

## Bước 7G.2 — Chuẩn bị pipeline refit/Test

Đã tạo pipeline bốn phương pháp và kiểm thử end-to-end chỉ trên fixture synthetic. Cả bốn fit trên 168 synthetic Development rows; 72 synthetic Test feature rows được dự đoán sau đó. Có 4 fit, 4 prediction chính, 4 prediction diagnostics, 288 prediction identities và 8 raw/clipped metric rows; target synthetic chỉ được mở sau khi bốn checkpoint prediction được kiểm tra. Không truy cập target nghiên cứu, không chạy research fit/predict, không refit mô hình cuối và không đánh giá Test thật. Model/checkpoint artifacts được lưu tách biệt, có checksum và provenance synthetic. Resume verification read-only không phát sinh fit/predict. Pipeline preparation và synthetic checks không đồng nghĩa phê duyệt research execution; protocol confirmation, academic acceptance và operational readiness vẫn false. Xem `docs/final_evaluation_pipeline_preparation.md` và các report/snapshot 7G.2.
Kiểm chứng 7G.2: 10 synthetic checks PASS, 0 FAIL/PENDING; 23 pytest items mới, full suite 749 passed, 0 failed/skipped và bảo toàn 726 node ID cũ. `pip check` sạch. Manifest có 33 file; 13 CSV và 5 JSON cấp đầu. Metric recomputation từ synthetic evaluation khớp với sai số tối đa 0. Chi tiết: `outputs/final_evaluation/pipeline_preparation/final_pipeline_preparation_report.json`.
## Bước 7G.3 — Refit cuối trên Development Set

Đã thực hiện đúng 4 fit được cấp phép cho ba baseline và Random Forest Reference khóa trên 13.915 dòng Development; 0 predict, 4 checkpoint, 0 retry. Không truy cập target Test, không tính metric, không tuning và không chọn lại mô hình. Lưu model/checkpoint kèm checksum và provenance trong `outputs/final_evaluation/refit/`; kiểm tra resume chỉ đọc. Handoff 7G.4 giữ `ready_for_test_execution=false`, `test_evaluated=false`, `academic_acceptance=false`. Xem [docs/final_refit_research.md](final_refit_research.md).

Kiểm tra cuối 7G.3: 762 passed, 0 failed, 0 skipped; 749 node ID cũ được bảo toàn, 13 item mới. `pip check` sạch. Bảo toàn SHA-256: 1.174/1.177 không đổi, 3 thay đổi cho phép, không thiếu/không đổi ngoài phạm vi. Manifest refit: 32/32 artifact hash và kích thước hợp lệ.

## B??c 7G.4 ? Final Test Evaluation (2026-12-08)
?? ho?n t?t k? thu?t ??nh gi? Test cho ba baseline v? Random Forest Reference ?? kh?a. 0 research fit, 4 research predict, 4 checkpoint; Test target ch? ???c n?p sau freeze d? ?o?n. C? 13.856 prediction identities, 8 metric rows v? sai s? metric recomputation t?i ?a 0. Test c? 3.464 gi? quan s?t, 40 gi? l?ch thi?u kh?ng ???c n?i suy. Handoff 7G.5 ???c t?o; ch?a l?m reporting/visualization, `academic_acceptance=false`, `operational_readiness=false`. Full suite: 778 passed, 0 failed/skipped; 16 pytest item m?i, 762 node ID c? ???c b?o to?n; `pip check` s?ch. Chi ti?t: [docs/final_test_research.md](final_test_research.md).
??i chi?u SHA-256 7G.4: 1.388/1.391 ???ng d?n baseline kh?ng ??i, 3 thay ??i t?i li?u ???c ph?p, kh?ng c? file thi?u ho?c thay ??i ngo?i ph?m vi. Ph?t hi?n hai summary SHA l?ch s? 7F.4/7F.5 ?? t?n t?i tr??c baseline nh?ng b? b? kh?i snapshot; gi? nguy?n, digest tr??c kh?ng c? n?n ghi nh?n l? gi?i h?n coverage, kh?ng tuy?n b? ?? x?c minh byte-for-byte.
## Bước 7G.5 — Final Evaluation Reporting & Visualization (2026-12-08)

Đã tổng hợp artifact Final Test đã lưu, tạo bảng và 28 biểu đồ 300 DPI, rà soát trực quan, tạo Notebook 07 (16 cell; 7/7 code cell thành công bằng `.venv`) và synthetic regression tests. Tám metric raw/clipped được tính lại, sai khác lớn nhất 0. Trong bước reporting không phát sinh research fit/predict, không parse lại dataset nguồn hoặc đọc lại Test target. Random Forest Reference vẫn là cấu hình đã khóa; không thực hiện chọn mô hình mới. Lịch sử SHA limitation và `.tmp` GB PENDING được giữ nguyên. `academic_acceptance=false`, `operational_readiness=false`. Xem [docs/final_evaluation_reporting.md](final_evaluation_reporting.md).

## B??c 7G.6 ? Nghi?m thu k? thu?t Final Evaluation

?? ki?m tra read-only h? s? 7G.1?7G.5. Configuration lock l? Random Forest Reference; Development c? 13.915 d?ng, Test c? 3.464 gi? quan s?t v? 40 gi? thi?u t? nhi?n. T?m raw/clipped metric rows ???c t?nh l?i t? actual v? frozen predictions, sai kh?c l?n nh?t b?ng 0. K?t qu? clipped Test: Global Mean MAE 174.722257; Hourly Mean 113.450937; Hour ? Workingday Mean 101.181910; Random Forest Reference 86.259093. M?c ti?u gi?m 20% so v?i Hourly Mean ??t tr?n Test quan s?t (ng??ng 90.760750; c?i thi?n 23.967933%). ??y kh?ng ph?i nghi?m thu h?c thu?t hay x?c nh?n v?n h?nh.

Acceptance c? 37 PASS, 0 FAIL v? 2 PENDING kh?ng ch?n. ?? m? ri?ng 28/28 PNG; Notebook 07 l?u b?ng ch?ng 7/7 code cell th?c thi th?nh c?ng, kh?ng ch?y l?i. Full pytest: 811 passed, 0 failed/skipped; gi? nguy?n 801 node ID c? v? th?m 10 item; `pip check` s?ch. T?ng 7G: 4 research fit, 4 research predict, 0 retry. B??c 7G.6 kh?ng fit/predict. Handoff ch? m? chu?n b? B??c 8; `academic_acceptance=false`, `operational_readiness=false`. Chi ti?t t?i [final_evaluation_acceptance.md](final_evaluation_acceptance.md) v? `outputs/final_evaluation/acceptance/`.

## B??c 8A ? Chu?n b? protocol ph?n t?ch sai s?
?? x?c minh handoff 7G.6, Random Forest Reference configuration lock v? metric summaries canonical; chu?n b? protocol 8B?8E, source/data access contracts, metric/group/visualization registries, decision register v? handoff review. Kh?ng ??c dataset ho?c row-level Test actual/prediction, kh?ng ph?n t?ch residual th?t, kh?ng fit/predict v? kh?ng t?o h?nh. R? canonical `0.6877159934807124` kh?p gi?a c?c ngu?n; gi? tr? `0.687715` ? t?i li?u 7G.4 l? hi?n th? c?t s?, kh?ng ph?i sai kh?c metric. Nh?m c?n review c?c ?? xu?t m?i; `academic_acceptance=false`, ch?a cho ph?p ch?y residual analysis. Chi ti?t t?i `docs/error_analysis_protocol.md`.
Ki?m ch?ng 8A: 28 PASS, 0 FAIL, 0 PENDING trong preparation checks; 16 synthetic pytest items m?i; 827 passed, 0 failed/skipped, b?o to?n 811 node ID c?; `pip check` s?ch. SHA-256: 1.531 file kh?ng ??i, 3 thay ??i t?i li?u hi?n c? ???c ph?p, 21 ???ng d?n m?i ???c ph?p, 0 thay ??i ngo?i ph?m vi, 0 file thi?u. Research fit/predict v? dataset row access ??u b?ng 0. Handoff `ready_for_residual_analysis_protocol_review=true`, `ready_for_residual_analysis_execution=false`.

## B??c 8B ? Residual Analysis & Extreme Error Cases

?? ho?n th?nh ph?n t?ch m? t? t? canonical Final Test artifacts ?? ??ng b?ng cho Random Forest Reference v? ba baseline. T?o c?c b?ng residual/error, error quantiles/coverage/concentration, Top 20 cases, paired baseline comparisons, 15 PNG v? Notebook 08. 8 metric rows ??i chi?u l?i kh?p canonical metrics v?i sai kh?c t?i ?a 0; 3.464 timestamp quan s?t ???c, 40 gi? thi?u t? nhi?n kh?ng ???c n?i suy. Kh?ng truy c?p dataset ngu?n v? kh?ng ph?t sinh research fit/predict. To?n b? 15 bi?u ?? ???c m? xem; Notebook 08 ch?y 7/7 code cells. Full suite: 848 passed, 0 failed/skipped; gi? 827 node ID c? v? th?m 21; `pip check` s?ch. C?c di?n gi?i h?c thu?t ?? nh?m ho?n thi?n. Academic acceptance v? operational readiness v?n `false`; handoff ch? cho ph?p chu?n b? 8C. Chi ti?t: [docs/residual_analysis.md](residual_analysis.md).

## Bước 8C — Temporal & environmental error analysis

Đã triển khai phân tích mô tả theo giờ, lịch, peak window đã khóa, tháng, season/weather code, các biến môi trường normalized, coverage ngày/tháng và so sánh baseline trên frozen Test artifacts. Metadata-only access được người dùng xác nhận, giới hạn đúng 13 cột metadata; quét 17.379 hàng vật lý theo chunk, giữ 3.464 hàng khớp `row_identifier + timestamp`; không đọc `cnt`, `casual`, `registered`. Kết quả, 15 biểu đồ, Notebook 08, kiểm thử và provenance ở `outputs/error_analysis/grouped/`. Trạng thái học thuật và vận hành vẫn false.


## Bước 8D — Model Interpretation & Feature Importance

Đã tạo các bảng mô tả MDI từ diagnostics final refit đã lưu của Random Forest Reference. 114 transformed features được đối chiếu với 18 parent features; family grouping và cumulative thresholds 50/75/80/90/95% được nhóm xác nhận cho mô tả, không dùng làm feature selection. Tạo 9 hình mới, tái sử dụng 2 hình đã QA ở 7G.6, và chạy Notebook 08 chỉ đọc artifact. Không đọc dataset, nạp model, fit hoặc predict. Kết quả và giới hạn tại `docs/model_interpretation.md`; academic acceptance và operational readiness vẫn false.

## B??c 8E ? Research Limitations & Practical Applications

?? ho?n th?nh k? thu?t B??c 8E b?ng evidence ?? l?u: ??i chi?u m?c ti?u, h?n ch? d? li?u/m? h?nh/??nh gi?, feasibility, ?i?u ki?n v?n h?nh v? future research. Kh?ng m? dataset, kh?ng n?p model, kh?ng fit/predict, kh?ng ??i Test hay metric. C?c m?c HCMC/2026?2028 ch?a ???c ??nh gi?; provenance SHA l?ch s? v? GB temporary-log v?n ???c gi? nguy?n l? gi?i h?n k? th?a. `academic_acceptance=false`, `operational_readiness=false`. Xem `docs/research_limitations_and_applications.md` v? `outputs/error_analysis/limitations/`.

## X?c minh k? thu?t B??c 8E

?? t?o evidence registry (38 d?ng), objective matrix (8 m?c), limitation register (20 m?c), claims register, feasibility/readiness v? 8 ?? xu?t nghi?n c?u `NOT_STARTED`. Acceptance checks: 44 PASS, 0 FAIL, 3 PENDING kh?ng ch?n (provenance k? th?a v? dataset kh?ng ???c m? l?i theo scope). Notebook 08 c? 58 cell; 26/26 code cell ch?y tr?n `.venv`, source 41 cell c? ???c gi?. Full pytest: 897 passed, 0 failed/skipped; 881 node ID c? gi? nguy?n, th?m 16. `pip check` s?ch. SHA scope: 1.723 file baseline, 1.719 kh?ng ??i, 4 t?i li?u/notebook thay ??i ???c ph?p, 0 unexpected, 0 missing, 22 path m?i. Manifest 15 entries ???c ki?m tra checksum. Kh?ng t?o figure m?i. Research fit/predict/model load/dataset access ??u b?ng 0. Handoff 8F m? nghi?m thu k? thu?t; academic acceptance v? operational readiness v?n false.

## B??c 8F ? Final Error Analysis Technical Acceptance

?? tri?n khai acceptance audit ch? ??c saved artifacts cho 8A?8E v? synthetic regression tests. Audit gi? l?i c?c PENDING provenance kh?ng ch?n, kh?ng m? l?i dataset/model, kh?ng fit/predict v? kh?ng ch?y l?i Notebook 08. Technical acceptance ch? ???c ??t PASS sau khi full pytest, pip check v? SHA-256 ki?m tra ho?n t?t. Handoff B??c 9 gi?i h?n ? metadata; academic acceptance v? operational readiness v?n false. Chi ti?t v? artifact ? docs/error_analysis_final_acceptance.md v? outputs/error_analysis/acceptance/.

## K?t qu? nghi?m thu B??c 8F

K?t qu? ki?m tra h? s? l?u: 8F t?o 31 acceptance checks PASS, 0 FAIL v? 3 PENDING kh?ng ch?n (provenance k? th?a). Full pytest ??t 928 passed, 0 failed, 0 skipped; b?o to?n 897 node ID c? v? th?m 31 test. pip check s?ch. SHA-256 ??i chi?u 1.723 ???ng d?n n?n: 1.720 kh?ng ??i, 3 thay ??i t?i li?u ???c ph?p, 0 ngo?i ph?m vi, 0 thi?u; dataset kh?ng ???c m? ho?c b?m. Notebook 08 v? c?c artifact nghi?n c?u l?ch s? ???c b?o to?n. Handoff 9 c? th? m? b??c chu?n b? demo khi technical acceptance PASS, nh?ng kh?ng c?p quy?n n?p m? h?nh ho?c d? b?o. Academic acceptance v? operational readiness v?n false.


## B??c 9A ? Application Requirements & Architecture Preparation

T?o h? s? y?u c?u ch?c n?ng/phi ch?c n?ng, traceability, ki?n tr?c 4 l?p, b?y trang UI, model/input/output contracts, artifact registry, decision register v? test strategy. X?c minh metadata/hash bytes c?a Random Forest Reference; kh?ng deserialize model, kh?ng ??c dataset, kh?ng fit/predict v? ch?a tri?n khai app. Synthetic tests m?i: 9; acceptance chu?n b?: 11 PASS, 0 FAIL, 2 PENDING kh?ng ch?n. Hai PENDING l? sai kh?c peak flags trong prediction contract l?ch s? v? raw schema/prediction policy b? thi?u trong handoff 8F; x? l? tr??c 9B. Academic acceptance v? operational readiness v?n false.


### X?c minh cu?i B??c 9A

Synthetic regression tests: 9/9 passed; full suite: 937 passed, 0 failed, 0 skipped; b?o to?n 928 node ID c? v? th?m 9. `pip check` s?ch. SHA-256 b?o v? 1.768 file hi?n h?u: 1.765 kh?ng ??i, 3 c?p nh?t t?i li?u ???c ph?p, 0 thay ??i ngo?i ph?m vi, 0 file thi?u v? 26 ???ng d?n m?i. Model artifact ch? ???c hash bytes, kh?ng deserialize; dataset kh?ng ???c truy c?p. Acceptance: 15 PASS, 0 FAIL, 2 PENDING kh?ng ch?n vi?c chu?n b?; hai PENDING ph?i x? l? tr??c khi tri?n khai service ? 9B.


## Bước 9A.1 — Application Input Contract Reconciliation

Đã xử lý hai PENDING của 9A bằng supplemental contract và handoff, không ghi đè historical prediction input contract hoặc handoff 8F. Historical contract có 11 raw + 9 engineered candidates; model Random Forest Reference đã khóa dùng CV18 gồm 11 raw + 7 derived. Fitted preprocessing metadata xác nhận 114 transformed features. Handoff 8F thiếu raw schema và clipping policy; bản bổ sung lấy chúng từ lock, CV schema, refit protocol, sidecar và preprocessing diagnostics có checksum. Reconciliation: 23 PASS, 0 FAIL/PENDING. Ba provenance PENDING từ Step 8 được giữ nguyên. Full suite đạt 955 passed, 0 failed/skipped; bảo toàn 937 node ID cũ, thêm 18; `pip check` sạch. SHA-256: 1.790 file baseline, 1.787 unchanged, 3 thay đổi tài liệu cho phép, 0 ngoài phạm vi, 0 thiếu, 16 đường dẫn mới. Không truy cập dataset, không deserialize model, không fit/predict. Model service chỉ sẵn sàng cho bước chuẩn bị; model loading và prediction vẫn chưa được cấp quyền. Academic acceptance và operational readiness false.
# Bước 9B.1 — Model Service preparation

Đã triển khai application services và synthetic regression tests. Không deserialize model thật, không chạy prediction thật, không fit/predict nghiên cứu và không truy cập dataset. Model loading/demo prediction tiếp tục cần authorization riêng; academic acceptance và operational readiness vẫn false. Chi tiết ở `docs/application_model_service.md` và `outputs/application/model_service/preparation/`.


## B??c 9B.2 ? trusted model loading v? runtime inspection
Ho?n t?t m?t l?n deserialize c? authorization DEC12 ??i v?i ??ng artifact Random Forest Reference final refit. Runtime inspection ch? ??c thu?c t?nh fitted: 11 raw, 18 parent, 114 transformed features v? 100 trees; kh?ng predict/transform/fit. Ba provenance PENDING k? th?a ???c gi? nguy?n; DEC13 v?n false. Xem `docs/application_model_loading.md` v? `outputs/application/model_service/loading/`.


## B??c 9B.3 ? Demo Prediction & Model Service Acceptance
D?ng quy?n DEC12/DEC13 m?i, gi?i h?n m?t l?n deserialize v? hai l??t predict: m?t single-hour v? m?t batch 24 gi?, t?ng 25 k?t qu?. Fixtures l? gi? ??nh k? thu?t; kh?ng d?ng dataset ho?c ground truth. CSV ???c ki?m tra round-trip, bi?u ?? 24 gi? ?? xem tr?c quan. Full pytest: 991 passed, 0 failed/skipped; gi? 988 node ID c? v? th?m 3; `pip check` s?ch. Ba provenance PENDING t? Step 8 v? gi?i h?n SciPy sidecar v?n ???c gi?. Academic acceptance v? operational readiness false. Xem `docs/application_demo_prediction.md`.

## B??c 9C ? Streamlit UI Design, Application Shell & Navigation

?? t?o entry point `app.py`, c?u h?nh giao di?n c?c b? v? b?y trang ti?ng Vi?t d?ng chung package `bikeflow_app`. ?i?u h??ng, tr?ng th?i phi?n v? component t?i s? d?ng ?? ???c ki?m th?; kh?ng trang n?o ??c dataset ho?c g?i Model Service. D? ?o?n ch?a ???c b?t. Ki?m th? tr?nh duy?t ???c x?c nh?n ? c?a s? quan s?t ???c; ma tr?n viewport desktop/laptop/tablet/mobile v?n l? gi?i h?n c?n ki?m tra th?m. Handoff 9D ???c t?o ?? chu?n b? t?ch h?p dashboard/ph?n t?ch. Academic acceptance v? operational readiness v?n false. Xem `docs/application_ui_design_and_navigation.md` v? `outputs/application/ui_design/`.

### Verification 9C

Full suite ??t 1.007 passed, 0 failed, 0 skipped; b?o to?n 991 node ID c? v? th?m 16. `pip check` s?ch. Acceptance: 18 PASS, 0 FAIL, 4 PENDING kh?ng ch?n (viewport matrix, screenshot persistence, Pandas pin mismatch v? nh?m check provenance g?m b?n PENDING k? th?a). B?o v? SHA-256: 1.896 ???ng d?n ??u v?o, 1.893 kh?ng ??i, ba s?a ??i t?i li?u ???c ph?p, kh?ng c? file thi?u ho?c thay ??i ngo?i ph?m vi. Handoff 9D ch? m? kh?u chu?n b? t?ch h?p Dashboard/ph?n t?ch d? li?u.


## B??c 9D.1 ? Dashboard integration

Trang T?ng quan ???c t?ch h?p v?i accepted summary artifacts qua dashboard-only allowlist v? checksum snapshot 9C. Ch? Final Test `observed_test_rows` ???c d?ng cho model comparison; demo ???c ghi hypothetical/no ground truth. S?u page shell kh?c v? navigation ???c gi? nguy?n. Kh?ng truy c?p dataset, kh?ng load model, kh?ng predict, kh?ng fit/refit, kh?ng t?nh l?i metrics. Mismatch runtime Pandas 3.1.1 v?i requirements pin 3.0.6 ???c gi? l?m dependency consistency limitation; kh?ng t? s?a m?i tr??ng. Xem `docs/application_dashboard.md` v? artifact report 9D.1.
## Bước 9D.2 — Tích hợp trang Dữ liệu

Đã thay page shell Dataset bằng trang chỉ đọc accepted summary artifacts của Bước 2, 3, 5 và metadata model cuối. Dataset Service dùng allowlist 17 nguồn có SHA-256 khớp snapshot 9D.1, kiểm tra strict JSON/CSV, path containment, numeric finiteness và schema; không đọc/rehash dataset, không load model hoặc transform. Giao diện gồm nguồn/cấu trúc, dictionary và summary có thể lọc, data quality/temporal gaps, cleaning/outlier diagnostics, final-vs-historical schemas, preprocessing metadata và temporal split. Xem `docs/application_dataset.md` và `outputs/application/dataset/`. Academic acceptance và operational readiness vẫn false.

### Kiểm chứng cuối 9D.2

Full pytest đạt 1.032 passed, 0 failed, 0 skipped; bảo toàn 1.017 node ID cũ và thêm 15. `pip check` sạch. Streamlit và AppTest render trang Dataset; kiểm tra browser xác nhận tuyến Dataset → Tổng quan. SHA report đối chiếu protected baseline 9D.1 với các thay đổi 9D.2 được phép; dataset không được mở hoặc băm. KPI đã được sắp xếp lại thành hai hàng sau QA để hiển thị rõ hơn. Pandas runtime/pin mismatch, ma trận viewport và screenshot file vẫn PENDING; provenance PENDING kế thừa được giữ nguyên. Handoff 9D.3 chỉ cho phép chuẩn bị tích hợp Data Analytics; academic acceptance và operational readiness vẫn false.


## B??c 9D.3 ? Trang Ph?n t?ch d? li?u

?? t?ch h?p Data Analytics t? accepted EDA summary artifacts v? 12 PNG ?? l?u. D?ch v? ch? ??c allowlist, x?c minh SHA/schema v? gi? ph?m vi EDA tr?n outer Train. Daily per-date CSV 440 d?ng ???c b?o v? b?ng checksum nh?ng kh?ng n?p n?i dung. Final CV schema (11 raw, 18 parent, 114 transformed) ???c ??i chi?u ri?ng v?i historical 20-feature schema; kh?ng n?p model, kh?ng truy c?p/rehash dataset v? kh?ng ch?y l?i EDA. Ki?m th?, runtime status, dependency mismatch, visual QA v? handoff 9D.4 ???c ghi trong `docs/application_data_analytics.md` v? artifact report; academic acceptance v? operational readiness v?n false.

Ki?m ch?ng ho?n t?t 9D.3: 12 ki?m th? m?i, full suite 1.044 passed; b?o to?n 1.032 node ID c?. `pip check` s?ch nh?ng Pandas runtime 3.1.1 kh?c pin 3.0.6 n?n gi? PENDING. Streamlit server kh?i ??ng local v? AppTest render ??t; browser host kh?ng kh? d?ng n?n screenshot/viewport/browser navigation v?n PENDING. 18/19 b?ng EDA ???c n?p (b?ng daily per-date ???c hash-only/excluded), ?? 12 PNG; kh?ng truy c?p dataset, model ho?c ch?y EDA. Handoff 9D.4 ch? h??ng t?i b??c nghi?m thu t?ch h?p, kh?ng m? trang ti?p theo.

Ki?m tra provenance sau r? so?t ?? ph?t hi?n m?t blocking scope violation c?n n?u r?: b??c th?m d? schema ban ??u ??c nh?m 2 d?ng t? daily aggregate tr??c khi ngu?n n?y ???c lo?i kh?i allowlist. Trang v? service cu?i kh?ng s? d?ng/??c l?i b?ng; tuy nhi?n l?i ?? x?y ra n?n nghi?m thu k? thu?t v? readiness 9D.4 ???c gi? false, ch? nh?m xem x?t.


## B??c 9D.3.1 ? remediation s? c? truy c?p

?? b? sung allowlist/classification fail-closed cho Analytics v? ki?m tra quy?n tr??c hash/parser; test synthetic x?c nh?n t? ch?i tr??c content I/O. S? c? l?ch s?, ANA-47 FAIL v? readiness=false ???c gi? nguy?n. Root cause ???c x?c ??nh ? m?c quy tr?nh probe tr??c allowlist; command/callsite v? ?nh h??ng ti?m t?ng l?n Figure 02 v?n PENDING. Incident ?ang `REMEDIATED_PENDING_REVIEW`, ch?a ???c ??ng; kh?ng m? daily aggregate ho?c dataset. Xem `docs/application_analytics_incident_remediation.md` v? `outputs/application/analytics/remediation/9d3_1/`.


## B??c 9D.3.2 ? ??i chi?u evidence l?ch s?

?? ??i chi?u b?n m?c SHA A/B/C/D t? snapshot v? metadata l?u s?n; kh?ng m?/hash daily_demand.csv ho?c dataset. Digest c?c path c? d? li?u ? A/B kh?ng ??i; B?C c? ba thay ??i ??ng allowlist; C?D kh?ng c? thay ??i path chung. Figure 02 c? SHA gi?ng nhau ? c?c m?c, ?? c? t? EDA Step 4 v? kh?ng c? b?ng ch?ng t?i t?o trong 9D.3; impact ???c k?t lu?n ?kh?ng quan s?t th?y ?nh h??ng trong evidence hi?n c??, kh?ng kh?ng ??nh tuy?t ??i. Exact pre-patch digest c?a Analytics Service c?n thi?u; Git/backup kh?ng c?. Handoff ch? chu?n b? exception review, incident v? 9D.4 readiness v?n false. Xem `docs/application_analytics_evidence_reconciliation.md`.


## B??c 9D.3.3 ? chu?n b? xem x?t ngo?i l?

?? x?c minh h? s? 9D.3.2, ki?m tra l?i access-control v? regression, ??ng th?i l?p h? s? xin nh?m x?c nh?n DEC-01?DEC-05. Pytest m?c ti?u ??t 78/78; full suite 1.069 passed, 0 failed, 0 skipped; pip check s?ch. Kh?ng s?a source/tests, kh?ng ??c ho?c b?m artifact b? h?n ch? hay dataset. Do ch?a c? quy?t ??nh th?c t? c?a nh?m, exception ch?a ???c ph? duy?t, incident v?n m?, historical ANA-47 FAIL ???c gi? nguy?n v? readiness 9D.4=false. Xem `docs/application_analytics_final_acceptance.md` v? `outputs/application/analytics/remediation/9d3_3/`.


## B??c 9D.3.3 ? ngo?i l? ???c ch?p nh?n

Nh?m x?c nh?n DEC-01?DEC-05; incident `ANALYTICS-9D3-ACCESS-001` ??ng v?i `CLOSED_WITH_DOCUMENTED_EXCEPTION`. Historical unauthorized read v? ANA-47 FAIL ???c b?o to?n; exact pre-patch baseline/patch byte-scope v?n kh?ng c?. Nghi?m thu b? sung Data Analytics ??t theo evidence hi?n t?i: 1.069 pytest passed, pip check s?ch, current SHA kh?ng c? unexpected/missing. B?n nh?m PENDING kh?ng ch?n v?n ???c gi?. Handoff cho ph?p b?t ??u review 9D.4 nh?ng 9D.4 ch?a ch?y; academic/operational acceptance v?n false. Xem `docs/application_analytics_final_acceptance.md`.


## B??c 9D.4 ? t?ch h?p Dashboard, Dataset v? Data Analytics

Ba trang ???c ki?m tra ??ng b? b?ng handoff 9D.1/9D.2/9D.3.3, canonical summaries, AppTest navigation v? regression suite. Cross-page split/scope, Final Test metrics v? feature-schema stages nh?t qu?n. Historical ANA-47 FAIL c?ng exception 9D.3.3 ???c gi? nguy?n, kh?ng s?a b?o c?o c?. Full suite: 1.075 passed, 0 failed, 0 skipped; gi? 1.069 node ID c? v? th?m 6 tests. Pip check s?ch. Streamlit localhost startup/health pass. Browser host kh?ng kh? d?ng n?n browser navigation, screenshot v? responsive matrix l? PENDING; Pandas pin mismatch, row-count discrepancy v? b?n provenance PENDING v?n ???c ghi nh?n. Readiness ch? m? 9E nh? b??c ri?ng; model loading/prediction, academic acceptance v? operational readiness v?n false. Xem `docs/application_dashboard_dataset_analytics_integration.md` v? `outputs/application/integration/`.
## Bước 9E — Model Evaluation page

Trang Đánh giá mô hình đã được tích hợp với summary Step 6–8 qua registry allowlist có SHA-256. Trang có 8 tab, hiển thị baseline/initial Train–Validation, temporal CV, RF/GB tuning, Outer Validation selection, Final Test, error aggregates và MDI summaries. Initial comparison Step 6 được ghi là hoàn tất về kỹ thuật; academic acceptance vẫn PENDING. Error Analysis chỉ dùng aggregate; không đọc row-level predictions/residuals.

Kiểm thử mục tiêu 9E đạt 11/11; full suite đạt 1.086 passed, 0 failed, 0 skipped. Bảo toàn 1.075/1.075 node ID cũ và thêm 11 node ID. Pip check sạch. AppTest xác nhận 8 tab; Streamlit localhost startup/health đạt, process đã dừng. Browser/screenshot/viewport còn PENDING. Pandas runtime 3.1.1 khác requirements pin 3.0.6, không chỉnh trong bước này. Model loading, prediction, fit, CV/tuning execution, dataset access và research recomputation đều không được thực hiện. Academic acceptance=false, operational readiness=false. Xem `docs/application_model_evaluation.md` và `outputs/application/model_evaluation/`.


## B??c 9F.1 ? Chu?n b? trang Demand Prediction

Trang nh?p li?u ?? d?ng canonical raw schema 11 c?t, adapter calendar Sunday=0, season/holiday/workingday nh?p t??ng minh, weather normalized, request preview m?t gi? v? 24 gi? fixed-origin v?i weather ri?ng cho t?ng gi?. Prediction v? CSV controls v?n kh?a. Synthetic regression: 9/9; full pytest: 1.095 passed, 0 failed, 0 skipped; b?o to?n ?? 1.086 node ID c? v? th?m 9. `pip check` s?ch. Streamlit localhost health=200, process ?? d?ng. SHA tr?n 2.069 baseline path: 2.066 unchanged, 3 allowed modifications, 0 unexpected, 0 missing, 28 path m?i; 51 ???ng d?n h?n ch? kh?ng ???c truy c?p/b?m. Ba pending kh?ng ch?n g?m 9E historical digest discrepancies, pandas runtime/pin mismatch v? browser screenshot/viewport QA. B?n provenance limitation k? th?a c?ng metadata discrepancy, incident ANA-47 exception v? uncertainty Figure 02 ???c gi? nguy?n. Handoff ch? m? authorization review ? 9F.2; model loading/prediction, dataset access, academic acceptance v? operational readiness v?n false. Xem `docs/application_demand_prediction_preparation.md` v? `outputs/application/demand_prediction/preparation/`.
## Hoàn thiện demo BikeFlow AI

Demand Prediction đã nối với Model Service, Input Validator, Prediction Service và CSV Export Service. Local demo policy riêng chỉ cho phép Random Forest Reference có đúng artifact SHA-256 và fingerprints trong canonical contract; model nạp lười khi người dùng yêu cầu, không nạp khi import. Hỗ trợ request một giờ và 24 giờ; dùng cùng một bộ normalized weather cho 24 giờ chỉ khi người dùng chủ động chọn. Hiển thị kết quả, daily summary và biểu đồ; CSV dùng app-only exporter. Hai shell Future Scenarios và Bike Operations được ẩn khỏi navigation, còn năm trang có chức năng được giữ nguyên.

Kiểm tra thực tế bằng AppTest: request giả định một giờ tại 2026-06-15 08:00 trả 517.88 lượt; batch 24 giờ trả 24 kết quả, tổng 5010.97, trung bình 208.79, cao nhất 517.88 lúc 08:00 và thấp nhất 4.34 lúc 03:00. Đây là hypothetical inputs, không có ground truth. Streamlit localhost khởi động; health và trang chủ HTTP đều trả 200. Full pytest: 1,097 passed, 0 failed, 0 skipped; bảo toàn 1,095 node ID cũ và thêm 2 test authorization. Pip check sạch.

Requirements pin pandas và NumPy được đồng bộ với versions đã lưu cùng model/runtime (pandas 3.1.1, NumPy 2.5.5), không thay đổi .venv. Kiểm tra toàn bộ 129 exact pins còn cho thấy 37 package pins khác với phiên bản đang cài; pip check sạch chỉ xác nhận dependency không xung đột, không chứng minh lock tái lập chính xác. Chưa cập nhật hàng loạt các pins không liên quan.

Nhóm cần tự chạy thử các input khác, hiểu season/calendar/weather assumptions và kiểm tra kết quả/giới hạn trước khi trình bày. Academic acceptance và operational readiness vẫn false.
*** End of File


## Tinh giản Demand Prediction UI — hoàn tất

Trang dự đoán được đơn giản hóa bằng các lựa chọn tiếng Việt cho ngày/giờ, mùa, ngày lễ và điều kiện thời tiết. Adapter tự tính tháng, weekday (Sunday=0), workingday và ánh xạ sang 11 cột canonical; kịch bản/giả định thời tiết được tạo nội bộ. Hỗ trợ một giờ và 24 giờ, tùy chọn nâng cao để nhập weather theo từng giờ, kết quả, biểu đồ ngày và CSV. Model chỉ nạp và dự đoán khi người dùng bấm nút; kết quả cũ được xóa khi input đổi. Mùa không có giá trị mặc định, người dùng phải chọn rõ ràng.

Mapping mùa theo `data/raw/Readme.txt`: 1 xuân, 2 hạ, 3 thu, 4 đông; khác biệt tài liệu UCI được giữ là giới hạn, không suy mùa từ ngày. Thời tiết dùng mapping 1–4 theo Readme; độ ẩm % chia 100. Vì công thức temp/atemp và đơn vị gió chưa đủ thống nhất, UI dùng các mức tương đối 0,25/0,50/0,75 và không tuyên bố °C/km/h. AppTest thực tế với giả định 15/06/2026, mùa hạ: một giờ 481.55; 24 giờ 24 kết quả, tổng 5090.18, trung bình 212.0908, cực đại 481.55 lúc 08:00, cực tiểu 4.14 lúc 03:00. Các giá trị là demo giả định, không có ground truth. Không thay đổi model/nghiên cứu hoặc truy cập dataset.
