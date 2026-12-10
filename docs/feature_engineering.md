# Bước 5 — Phần A: chia dữ liệu và schema

## Mục tiêu và phạm vi

Phần A đọc dữ liệu đã làm sạch `data/processed/hour_cleaned.csv`, đọc các ranh giới đã chốt trong `outputs/eda/eda_scope.json`, rồi tách theo timestamp thành train, validation và test. Dữ liệu gốc và cleaned không bị sửa. X, y và metadata được tạo trong bộ nhớ; không xuất các bản sao của tập dữ liệu.

Đây mới là thiết lập dữ liệu và schema ứng viên. Chưa tạo đặc trưng dẫn xuất, mã hóa, chuẩn hóa, điền thiếu, fit bộ tiền xử lý, tính baseline hoặc huấn luyện mô hình.

## Phương pháp chia

Các mốc được đọc trực tiếp từ `eda_scope.json` và áp dụng theo khoảng timestamp đóng. Thứ tự thời gian được giữ nguyên; không shuffle và không dùng chia ngẫu nhiên. Kiểm tra xác nhận mỗi bản ghi chỉ thuộc một tập, ngày lịch không bị chia đôi, tổng số dòng được bảo toàn và ghép ba phần theo thời gian tái tạo cleaned data.

Giờ không xuất hiện vẫn được xem là thiếu bản ghi; không thêm dòng và không gán `cnt=0`. Số giờ kỳ vọng dùng lưới thời gian naive giữa hai mốc của từng tập, không điều chỉnh múi giờ hay daylight saving time.

## Schema ứng viên

Allowlist đầu vào ban đầu theo đúng thứ tự: `season`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`. `cnt` là target. `instant`, `dteday`, `timestamp` được tách thành metadata để truy vết và kiểm tra thời gian, không đi vào X.

`casual` và `registered` bị loại vì là thành phần trực tiếp của `cnt`. `yr` là mã năm 2011–2012, không phải biến thời gian phù hợp để ngoại suy trực tiếp sang 2026–2028. Đây là lý do loại cột theo thiết kế hiện tại; không gộp tất cả thành cùng một loại target leakage.

Schema ghi nhóm biến phân loại, nhị phân, số liên tục, kiểu dữ liệu quan sát được, thứ tự cột, biến loại trừ và các đặc trưng dẫn xuất chỉ ở mức ứng viên. Không có giá trị của đặc trưng dẫn xuất nào được tạo trong Phần A.

## Khả năng có sẵn lúc dự báo

Các đặc trưng lịch có thể biết từ timestamp và lịch phù hợp Washington D.C. Mã `season` cần được nhóm rà soát do khác biệt metadata đã ghi nhận.

Các cột thời tiết trong UCI là quan sát lịch sử. Khi dự đoán 24 giờ tới, các biến thời tiết chỉ khả dụng nếu lấy từ dự báo thời tiết hoặc một kịch bản đã được xác định trước thời điểm dự đoán. Không dùng quan sát thời tiết tương lai như thể đã biết trước.

## Sản phẩm và cách chạy

Chạy từ thư mục gốc dự án:

```powershell
.\.venv\Scripts\python.exe -m src.data_splitting
```

Chương trình tạo:

- `outputs/preprocessing/feature_schema.json`
- `outputs/preprocessing/split_summary.csv`
- `outputs/preprocessing/split_report.json`

Ba bảng X/y và metadata chỉ tồn tại trong bộ nhớ. Báo cáo không chứa thống kê phân phối `cnt` của validation/test.

Kết quả chạy hiện tại:

| Tập | Số dòng | Tỷ lệ | Ngày lịch | Giờ kỳ vọng | Giờ quan sát | Giờ thiếu | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 10.437 | 60,0552% | 440 | 10.560 | 10.437 | 123 | 98,8352% |
| Validation | 3.478 | 20,0127% | 145 | 3.480 | 3.478 | 2 | 99,9425% |
| Test | 3.464 | 19,9321% | 146 | 3.504 | 3.464 | 40 | 98,8584% |

Tổng ba tập là 17.379 dòng. Các con số mô tả cấu trúc/độ bao phủ, không phải thống kê phân phối nhu cầu của validation/test.

## Giới hạn và phần nhóm cần xác nhận

- Dữ liệu lịch sử chỉ thuộc Washington D.C. 2011–2012, không đại diện trực tiếp TP.HCM.
- Mã `yr` không thể dùng như xu hướng năm cho giai đoạn 2026–2028.
- Cần có dự báo/kịch bản thời tiết để đánh giá khả năng dùng thời tiết khi vận hành.
- Nhóm cần rà soát allowlist 11 cột, vai trò metadata, các cột loại trừ và xác nhận quyết định học thuật trước các bước sau.
- Hoàn thành kỹ thuật Phần A không đồng nghĩa đã nghiệm thu học thuật Bước 4 hoặc toàn bộ Bước 5.

## Ghi chú triển khai

Codex hỗ trợ khung module, kiểm tra dữ liệu, test độc lập, notebook và tài liệu. Nhóm cần trực tiếp đọc/giải thích mã, kiểm tra các báo cáo thực tế và tự xác nhận schema ứng viên. Nhật ký chi tiết nằm trong `docs/AI_USAGE.md`.

## Phần B — Feature Engineering

### Phạm vi

Phần B tái sử dụng ranh giới trong `outputs/eda/eda_scope.json`: train 10.437 dòng, validation 3.478 dòng, test 3.464 dòng. Các phép biến đổi áp dụng cùng quy tắc xác định trước cho mỗi tập; không shuffle, không fit tham số, không mã hóa bằng encoder và không scale. Target `cnt` chỉ được dùng để tính bảng bằng chứng giờ cao điểm của **train**; hàm tạo đặc trưng chỉ nhận X và metadata lịch, không nhận target. Raw và cleaned không bị sửa.

### Đặc trưng ứng viên

Giữ nguyên 11 cột gốc: `season`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`. Bổ sung 9 cột dẫn xuất theo thứ tự: `hour_sin`, `hour_cos`, `month_sin`, `month_cos`, `is_weekend`, `is_rush_hour`, `is_nonworking_peak`, `day_period`, `hour_workingday`. Tổng schema ứng viên là 20 cột.

- Mã hóa chu kỳ giờ: `sin(2π·hr/24)` và `cos(2π·hr/24)`.
- Mã hóa chu kỳ tháng: `sin(2π·(mnth−1)/12)` và `cos(2π·(mnth−1)/12)`.
- `is_weekend=1` khi `weekday` là Chủ nhật (0) hoặc Thứ bảy (6); dựa trên mã weekday đã được đối chiếu với ngày lịch.
- `is_rush_hour=1` khi `workingday=1` và giờ thuộc 07–09 hoặc 16–19, tính cả hai đầu mút.
- `is_nonworking_peak=1` khi `workingday=0` và giờ thuộc 12–16, tính cả hai đầu mút.
- `day_period`: night 00–05, morning 06–11, afternoon 12–17, evening 18–23.
- `hour_workingday`: nhãn phân loại dạng `h08_w1`, biểu diễn riêng tương tác giữa giờ và loại ngày.

Các ranh giới cao điểm và khoảng thời gian trong ngày là quy tắc ứng viên theo đặc tả/EDA, chưa được tối ưu hóa bằng mô hình và cần nhóm xác nhận. Các đặc trưng sin/cos có thể bổ sung thông tin trùng lặp với mã giờ/tháng ban đầu; `hour_workingday` có nhiều mức phân loại. Không one-hot encode ở Phần B.

### Kiểm tra thực tế

Module `src.feature_engineering` chạy thành công, tạo 9 đặc trưng cho ba tập trong bộ nhớ. Cả ba tensor bảng có 20 cột; không có giá trị thiếu/không hữu hạn trong đặc trưng mới. Các cặp sin/cos nằm trên đường tròn đơn vị trong sai số số học; độ lệch lớn nhất được kiểm tra xấp xỉ `2.22e-16` (giờ) và `1.11e-16` (tháng) trên train. Kiểm tra tính gần nhau tại ranh giới chu kỳ 23→0 giờ và tháng 12→1 đều đạt.

Bằng chứng train tính từ các giờ quan sát được:

| Nhóm giờ ứng viên | Số quan sát | Mean `cnt` | Median `cnt` |
|---|---:|---:|---:|
| Ngày làm việc 07–09 | 897 | 260,3913 | 234 |
| Ngày làm việc 16–19 | 1.202 | 315,2970 | 297 |
| Ngày làm việc ngoài hai khoảng | 5.031 | 87,8563 | 72 |
| Ngày không làm việc 12–16 | 695 | 280,2604 | 304 |
| Ngày không làm việc ngoài khoảng | 2.612 | 101,1283 | 65 |

Đây là thống kê mô tả theo train, không chứng minh quan hệ nhân quả hay tính tối ưu của các cửa sổ. Các giá trị thời tiết vẫn là quan sát lịch sử; khi dự báo vận hành cần dữ liệu dự báo/kịch bản thời tiết.

### Đầu ra và kiểm tra

- `outputs/preprocessing/feature_engineering_summary.csv`: 9 dòng đặc trưng mới, gồm quy tắc, kiểu/miền dự kiến, bằng chứng, khả dụng và trạng thái rà soát.
- `outputs/preprocessing/engineered_feature_schema.json`: schema 20 cột và phân nhóm kiểu dữ liệu.
- `outputs/preprocessing/feature_engineering_report.json`: kích thước, kiểm tra chu kỳ, miền giá trị, leakage, checksum và trạng thái rà soát.
- `outputs/preprocessing/peak_window_evidence.csv`: năm nhóm giờ đối chiếu trên train.
- `outputs/preprocessing/figures/01_cyclical_encoding.png`: minh họa công thức chu kỳ (không phải dữ liệu nhu cầu).
- `outputs/preprocessing/figures/02_peak_hour_features.png`: mean theo giờ/loại ngày từ train.
- `notebooks/04_feature_engineering_preprocessing.ipynb`: Phần B bổ sung sau Phần A; các phần C–E chỉ là tiêu đề Markdown.

Notebook có 8 code cell và đã chạy thành công bằng Python `.venv`. Toàn bộ suite có 108 test passed. Hai hình ảnh đã được xem trực tiếp: nhãn và phạm vi train hiển thị; biểu đồ giờ cao điểm cho thấy các vùng ứng viên nhưng vùng tô chỉ là giả thuyết.

### Nhóm cần rà soát

Nhóm cần giải thích được công thức sin/cos, ánh xạ weekday, các đầu mút của hai cửa sổ cao điểm, cách dùng `day_period`/`hour_workingday`, sự dư thừa tiềm năng với biến gốc và điều kiện có sẵn của dự báo thời tiết. Tự quyết định giữ hay bỏ các ứng viên trước bước tiếp theo; hiện `student_decision` còn trống và `review_status` vẫn chờ nhóm. Bước 5 Phần B hoàn thành kỹ thuật không đồng nghĩa nghiệm thu học thuật hoặc bắt đầu Phần C.

## Phần C — Encoding và Scaling

### Phạm vi và nguyên tắc

Phần C dùng schema 20 đặc trưng ứng viên của Phần B, giữ nguyên ranh giới train/validation/test. Encoder và scaler chỉ được `fit` trên 10.437 dòng train. Validation và test chỉ được `transform` để kiểm tra cấu trúc và khả năng dùng lại estimator; không đọc target của hai tập này. Ma trận đã biến đổi chỉ tồn tại tạm trong bộ nhớ, không lưu thành bộ dữ liệu huấn luyện.

Nhóm categorical gồm `season`, `mnth`, `hr`, `weekday`, `weathersit`, `day_period`, `hour_workingday`; nhóm numerical gồm `temp`, `atemp`, `hum`, `windspeed`, `hour_sin`, `hour_cos`, `month_sin`, `month_cos`; nhóm binary gồm `holiday`, `workingday`, `is_weekend`, `is_rush_hour`, `is_nonworking_peak`. Ba nhóm không giao nhau và bao phủ đủ 20 cột theo schema hiện tại.

### One-Hot Encoding

`OneHotEncoder(handle_unknown="ignore", drop=None, dtype=np.float64, sparse_output=True)` được fit một lần trên categorical của train. Tên và số cột được lấy từ encoder đã fit qua `get_feature_names_out()`/`categories_`, không tự suy ra từ validation hoặc test. Trên dữ liệu train thực tế, 7 nhóm lần lượt sinh 4, 12, 24, 7, 4, 4 và 48 cột, tổng 103 cột One-Hot.

Giá trị mới hợp lệ chưa gặp lúc fit được mã hóa thành nhóm toàn số 0 cho biến đó do `handle_unknown="ignore"`; đây không phải cách chấp nhận mã sai miền. Hàm kiểm tra miền vẫn từ chối mã nghiệp vụ không hợp lệ. Khi vận hành cần theo dõi các category mới vì biểu diễn toàn số 0 không cho biết category cụ thể.

### StandardScaler

`StandardScaler(with_mean=True, with_std=True)` chỉ fit trên 8 biến numerical của train. Với dữ liệu train, mean và độ lệch chuẩn trước scaling lần lượt là: `temp` 0,459837 / 0,197366; `atemp` 0,442791 / 0,177289; `hum` 0,630545 / 0,197758; `windspeed` 0,195616 / 0,125666; `hour_sin` −0,006343 / 0,706614; `hour_cos` −0,005300 / 0,707551; `month_sin` 0,058859 / 0,675389; `month_cos` 0,134614 / 0,722679. Sau scaling, mean train xấp xỉ 0 và độ lệch chuẩn xấp xỉ 1 (ddof=0); không có cột hằng trong các biến này.

Đây là thay đổi thang đo, không biến các dữ liệu thành phân phối chuẩn và không loại bỏ đa cộng tuyến. Không scale binary hoặc One-Hot. Dữ liệu thời tiết vẫn ở thang chuẩn hóa nguồn; báo cáo không gán đơn vị vật lý chưa được xác minh. Mean/std của validation và test không cần bằng 0/1 vì scaler không fit trên các tập đó.

### Hai cấu hình tiền xử lý ứng viên

- Phương án tuyến tính: categorical qua One-Hot, numerical qua StandardScaler, binary passthrough.
- Phương án cây: categorical qua cùng One-Hot, numerical passthrough, binary passthrough.

Đây mới là kiểm tra phép biến đổi, chưa tạo `Pipeline`/`ColumnTransformer`, chưa huấn luyện hoặc so sánh mô hình và chưa chọn phương án tốt hơn. Đầu ra minh họa có 103 + 8 + 5 = 116 cột. Kích thước kiểm tra trong bộ nhớ là train 10.437×116, validation 3.478×116 và test 3.464×116.

### Đầu ra và kiểm tra kỹ thuật

- `src/preprocessing.py`: xác thực schema/miền, tạo factory estimator mới, fit riêng trên train, transform mà không fit lại, tạo summary và báo cáo.
- `tests/test_preprocessing.py`: kiểm tra train-only, category chưa gặp hợp lệ, miền sai, trạng thái estimator, cột binary, scaler và đầu ra.
- `outputs/preprocessing/encoding_summary.csv`: categories và số cột One-Hot từ encoder thực tế (7 dòng).
- `outputs/preprocessing/scaling_summary.csv`: tham số scaler và thống kê train trước/sau (8 dòng).
- `outputs/preprocessing/transformed_feature_names.csv`: ánh xạ 116 cột đầu ra sang cột nguồn.
- `outputs/preprocessing/preprocessing_report.json`: cấu hình, số liệu, kiểm tra và giới hạn.
- `outputs/preprocessing/figures/03_scaling_before_after.png` và `04_encoded_feature_counts.png`.
- `src/preprocessing_pipeline.py`: transformer sklearn tương thích cho Feature Engineering, hai cấu hình `ColumnTransformer`/`Pipeline`, kiểm tra tương đương với Phần C, clone và fit riêng theo fold; không chứa estimator hồi quy.
- `tests/test_preprocessing_pipeline.py`: kiểm tra factory chưa fit, transform, tên/schema đầu ra, tính tương đương, clone, category chưa gặp và fit state độc lập.
- Các kết quả Phần D được ghi trong `outputs/preprocessing/pipeline_configuration.json`, `pipeline_output_summary.csv`, `pipeline_feature_names.csv`, `pipeline_memory_summary.csv` và `pipeline_report.json`.
- Hai hình minh họa được lưu tại `outputs/preprocessing/figures/05_preprocessing_pipeline_architecture.png` và `06_pipeline_memory_comparison.png`.
- Notebook `04_feature_engineering_preprocessing.ipynb` có phần D riêng; phần E vẫn chưa thực hiện.

### Phần D — Pipeline và ColumnTransformer

`BikeFeatureEngineer` bọc lại các quy tắc đã có trong `src/feature_engineering.py` để Pipeline nhận 11 cột thô và tạo đúng 20 cột ứng viên. Transformer không nhận `y`, không học thống kê từ target và giữ thứ tự dòng. `ColumnTransformer` chia 7 categorical, 8 numerical và 5 binary: categorical dùng One-Hot, binary passthrough; numerical dùng `StandardScaler` cho cấu hình linear và passthrough cho cấu hình tree. `remainder="drop"` làm rõ rằng cột ngoài ba nhóm không được đưa vào ma trận.

Hai factory trả estimator mới, chưa fit. Chương trình thực nghiệm fit từng Pipeline riêng trên `X_train`; validation/test chỉ được transform để kiểm tra shape và giá trị hữu hạn. Các hàm cũng đối chiếu kết quả với các API đã chạy ở Phần C, kiểm tra category hợp lệ chưa gặp bằng dữ liệu synthetic riêng và kiểm tra clone theo fold synthetic. Đây là kiểm tra phần tiền xử lý; chưa huấn luyện mô hình và chưa tính MAE/RMSE/R².

Đầu ra sparse giảm bộ nhớ so với dense trong lần chạy hiện tại. Số cột categorical được học từ train thực tế, không ép theo số dự kiến. Trong cross-validation sau này, phải clone và fit lại toàn bộ Pipeline trong từng fold; không tái dùng Pipeline đã fit trên toàn train. Cần lưu ý quy tắc đặc trưng đã được đề xuất sau EDA trên toàn train, nên có thể ảnh hưởng lựa chọn trong các fold thời gian sớm. Category hợp lệ mới được `handle_unknown="ignore"` biểu diễn bằng nhóm toàn số 0 và cần được giám sát khi vận hành.

### Nhóm cần rà soát sau Phần D

Nhóm cần giải thích được vị trí transformer trong Pipeline, vai trò từng nhánh `ColumnTransformer`, lý do fit-train-only, cách hiểu all-zero category mới, lựa chọn cấu hình linear/tree và đánh đổi sparse. Nhóm cũng cần cân nhắc đặc trưng dư thừa/đa cộng tuyến và khả năng thông tin EDA toàn train ảnh hưởng các fold sớm. Trạng thái kỹ thuật không thay thế quyết định hoặc nghiệm thu học thuật; Phần E và huấn luyện chưa thực hiện.

Khi áp dụng cross-validation ở giai đoạn sau, phải fit encoder/scaler mới bên trong từng fold bằng Pipeline. Các quy tắc đặc trưng đã được đề xuất sau khi xem toàn bộ train nên cần ghi nhận khả năng thông tin từ giai đoạn train muộn hơn đã ảnh hưởng tới thiết kế fold sớm.

### Nhóm cần rà soát

Nhóm cần giải thích cấu hình encoder/scaler, ý nghĩa all-zero cho category mới, việc chỉ fit trên train, khác biệt giữa chiến lược tuyến tính/cây, và hạn chế do đặc trưng dư thừa (đặc biệt `temp`/`atemp` cùng các biến dẫn xuất từ lịch). Nhóm phải tự quyết định cấu hình ứng viên sẽ dùng ở phần sau. Trạng thái review học thuật vẫn chờ nhóm; hoàn tất kỹ thuật Phần C không đồng nghĩa nghiệm thu toàn bộ Bước 5.

## Bước 5 — Phần E: tổng hợp và bàn giao kỹ thuật

`src/preparation_reporting.py` đọc lại artifact A–D, kiểm tra schema 11+9=20, temporal split, index X/y/metadata và tái tạo hai Pipeline mới để fit trên X_train rồi transform cả ba split chỉ nhằm xác thực cấu trúc. Target không được truyền vào tiền xử lý; không xuất ma trận transformed, không lưu estimator đã fit và không huấn luyện mô hình.

Chạy từ thư mục gốc:

```powershell
.\.venv\Scripts\python.exe -m src.preparation_reporting
```

Các file Phần E được tạo trong `outputs/preprocessing/`:

- `preparation_artifact_manifest.csv`: kiểm kê 16 báo cáo A–D và 6 PNG, gồm kích thước file, SHA-256, schema/kích thước ảnh và trạng thái kiểm tra kỹ thuật.
- `feature_decision_register.csv`: 20 ứng viên, nguồn và giới hạn; giữ quyết định nhóm đã ghi, chuyển trạng thái sang `pending_re_review` nếu dấu vân tay bằng chứng thay đổi.
- `preparation_validation_checks.csv`: bằng chứng kiểm tra split, schema, leakage và transform.
- `prediction_input_contract.json`: allowlist đầu vào, quy tắc lịch, yêu cầu nguồn thời tiết, cột cấm và giới hạn chưa được nhóm xác nhận.
- `modeling_handoff.json`: API hiện có, factory Pipeline, nguyên tắc fit trong từng fold, baseline/mô hình chỉ ở mức đề xuất; không chứa fitted estimator hay metric.
- `preparation_final_report.json`: tổng hợp trạng thái kỹ thuật và rà soát học thuật riêng biệt.

Notebook `04_feature_engineering_preprocessing.ipynb` có phần E1–E11. Dữ liệu validation/test chỉ được dùng kiểm tra số hàng, schema, kiểu sparse và giá trị hữu hạn; không tính thống kê target. Hai Pipeline bàn giao là `src.preprocessing_pipeline.create_linear_preprocessing_pipeline()` và `create_tree_preprocessing_pipeline()`, đều tạo estimator mới chưa fit. Trong TimeSeriesSplit, cần tạo/clone và fit Pipeline riêng bên trong mỗi fold, không tái sử dụng ma trận đã fit trên toàn train.

## Giới hạn và quyết định còn chờ nhóm

Dữ liệu UCI là dữ liệu lịch sử Washington D.C. 2011–2012, không đại diện trực tiếp TP.HCM và không chứng minh dự báo thực tế 2026–2028. Thời tiết vận hành cần dự báo hoặc kịch bản sẵn có tại thời điểm dự đoán. Đặc trưng mùa, các quy tắc giờ cao điểm và lựa chọn giữ/loại biến dư thừa vẫn là quyết định ứng viên. `student_review_pending=true`, `academic_review_complete=false`; Bước 6 chưa bắt đầu.
