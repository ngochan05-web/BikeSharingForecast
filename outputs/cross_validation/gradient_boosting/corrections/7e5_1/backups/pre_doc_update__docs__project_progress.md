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
