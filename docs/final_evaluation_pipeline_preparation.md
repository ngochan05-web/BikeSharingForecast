# Bước 7G.2 — Chuẩn bị pipeline refit/Test và kiểm tra synthetic

## Phạm vi

Bước này chuẩn bị kỹ thuật cho quy trình refit cuối và đánh giá Test. Chỉ dữ liệu synthetic được fit, predict và đánh giá. Không đọc nội dung dataset nghiên cứu, không dùng target Development/Validation/Test thật, không refit mô hình nghiên cứu và không đánh giá Test thật.

Mô hình khóa vẫn là Random Forest Reference, theo configuration lock `f3a6f7586176fdd5dc6d85d24484268e0f31c3598619c16d32760eefa90d5210`. Pipeline tái sử dụng CV feature engineering và tree preprocessing 18 đặc trưng; preprocessing fingerprint được tính lại từ factory chưa fit là `191a8bebbfba15171995fd6fd75d59c351a6432882bcd16390355269998f85a4`. Fingerprint này là bằng chứng bổ sung của 7G.1, không được ghi ngược vào configuration lock lịch sử.

Ba baseline được tạo bằng estimator mới và fit riêng trên synthetic Development. RF pipeline lấy từ factory CV đã có. Registry bốn phương pháp còn là đề xuất cần nhóm xác nhận trước research execution.

## Cách ly đầu vào và thực thi

- Synthetic Development có 168 dòng; synthetic Test có 72 dòng, được tạo độc lập với seed 42. Mỗi fixture có một giờ bị bỏ trống có chủ ý; không nội suy. Weather category 4 xuất hiện trong synthetic Test nhưng không có trong synthetic Development.
- Development và Test synthetic không giao nhau theo row identity hoặc timestamp. Feature input chỉ gồm đúng 11 cột raw; metadata thời gian được giữ riêng.
- Cả bốn estimator được fit trước khi gọi synthetic Test feature provider. Mỗi model được lưu riêng trong `synthetic_models/`, kiểm SHA-256 và chỉ load lại từ thư mục synthetic đã tin cậy.
- Sau đó mỗi estimator có một lượt prediction diagnostics và một lượt prediction chính trên synthetic Test features. Prediction checkpoints không chứa actual; được ghi nguyên tử, kiểm checksum, timestamp, origin 00:00, giờ dự báo 0–23, row identity và clipping trước khi synthetic target accessor được gọi.
- Evaluation chỉ nhận đủ bốn SHA-256 checkpoint đã xác minh, ghép actual theo `row_identifier`, rồi tính raw/clipped MAE, RMSE, R² và mục tiêu giảm 20% so với synthetic Hourly Mean. Các số này chỉ kiểm tra luồng kỹ thuật, không phải kết quả nghiên cứu.
- Resume/verify chỉ kiểm tra model và prediction checkpoint synthetic. Kiểm tra này phát sinh 0 fit và 0 predict mới.

## Cấu hình và preprocessing

Random Forest dùng đúng cấu hình đã khóa trong registry/configuration lock: 100 cây, `criterion="squared_error"`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=1.0`, bootstrap, `random_state=42`, `n_jobs=2`. Encoder và transformer được fit cùng pipeline trên synthetic Development. Tree preprocessing không scale numeric, binary passthrough, OneHotEncoder `handle_unknown="ignore"`. Category chưa thấy được transform mà không làm đổi trạng thái encoder. Số transformed columns được đo từ matrix thực tế; không hard-code.

## API mới

- `src/final_refit_pipeline.py`: kiểm tra metadata 7G.1, tạo pipeline/baseline mới, synthetic authorization giới hạn ngân sách, validate input, fit và predict có diagnostics, ledger cho logical/physical calls.
- `src/final_model_persistence.py`: lưu model synthetic nguyên tử, checksum trước deserialize, prediction checkpoint có provenance và strict timestamp round-trip.
- `src/final_test_evaluation.py`: kiểm tra prediction identities/clipping, tính metric và success criterion trên synthetic scope.
- `src/final_evaluation_synthetic.py`: fixture/provider cách ly, CLI status-only mặc định, `--run-synthetic`, `--verify-synthetic`, `--resume-synthetic`.

Các helper không có đường gọi research loader và không bật research authorization. Refit authorization và Test authorization của 7G.1 tiếp tục false.

## Artifact

Artifact synthetic nằm ở `outputs/final_evaluation/pipeline_preparation/`; model và checkpoint synthetic nằm trong hai thư mục con riêng. Manifest liệt kê file, scope, kích thước và SHA-256, không tự băm chính nó. `final_pipeline_synthetic_predictions.csv` không có target; `final_pipeline_synthetic_evaluation.csv` chỉ thêm target synthetic sau khi checkpoints đạt kiểm tra.

Các file verification giữ riêng snapshot 7G.1, node inventory 7G.2, checksum trước/sau và các bản chạy synthetic tạm thời đã được chuyển vào các thư mục `outputs/verification/final_evaluation_7g2_superseded_*` để lưu lịch sử. Các bản tạm không phải kết quả nghiên cứu và không nằm trong manifest canonical.

## Giới hạn và trạng thái

Synthetic checks chứng minh các API hoạt động với fixture, không chứng minh hiệu năng trên dữ liệu Bike Sharing. Weather quan sát lịch sử không đồng nghĩa forecast weather. Gap=0 vẫn dựa trên giả định label availability. Proposal 7G.1, registry baseline và protocol cần nhóm xác nhận trước khi dùng dữ liệu nghiên cứu. Academic acceptance, operational readiness, research authorization, final refit và Test evaluation đều false.

Kết quả kiểm chứng: 10 synthetic preparation checks PASS, 0 FAIL, 0 PENDING; 4 file test mới thu thập 23 pytest items. Full suite: 749 passed, 0 failed, 0 skipped; 726 node ID cũ được giữ nguyên. `pip check` báo `No broken requirements found`. Manifest gồm 33 file synthetic vật lý (không tự băm manifest); thư mục có 13 CSV và 5 JSON cấp đầu, cùng 4 model joblib và 4 prediction checkpoints kèm metadata. Metric recomputation từ artifact evaluation có sai số tuyệt đối tối đa 0. Resume verification ghi nhận 0 fit/predict mới.

Chi tiết số test, pip check và SHA-256 nằm trong `outputs/final_evaluation/pipeline_preparation/final_pipeline_preparation_report.json` và các snapshot `outputs/verification/final_evaluation_7g2_*`.
