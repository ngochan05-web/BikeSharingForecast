# Bước 7G.1 — Chuẩn bị protocol refit cuối và đánh giá Test

## Phạm vi

Bước này chỉ kiểm tra metadata đã nghiệm thu và chuẩn bị quy trình cho bước thực nghiệm sau. Không fit/predict nghiên cứu, không nạp hay phân tích target Test, không tạo mô hình đã fit, không chạy lại CV/tuning và không chọn lại mô hình.

Hồ sơ 7F.5 ghi nhận technical acceptance đạt, 18 PASS, 0 FAIL và 2 PENDING không chặn kỹ thuật. Handoff chọn `random_forest_reference`, khóa cấu hình và giữ `academic_acceptance=false`. Handoff 7F.5 không cấp quyền research execution, final refit hay Test evaluation.

## Mô hình và đặc trưng đã khóa

Mô hình đã chọn theo hồ sơ 7F.5 là Random Forest Reference. Cấu hình khóa lấy từ `outputs/model_selection/final_selection/final_model_configuration_lock.json`: 100 cây, `criterion=squared_error`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=1.0`, `bootstrap=true`, `random_state=42`, `n_jobs=2`. Configuration fingerprint: `f3a6f7586176fdd5dc6d85d24484268e0f31c3598619c16d32760eefa90d5210`.

Protocol kế thừa schema CV đã xác nhận gồm 11 raw input và 7 derived feature (18 candidate features): `hour_sin`, `hour_cos`, `month_sin`, `month_cos`, `is_weekend`, `day_period`, `hour_workingday`. Nhóm categorical/binary/numerical lần lượt có 7/3/8 cột. Hai peak flags không được dùng. Đây chưa phải feature selection học thuật cuối cùng.

Model lock lịch sử không có trường preprocessing fingerprint riêng. Bước 7G.1 đọc cấu hình từ factory tree unfitted hiện có, tạo fingerprint protocol mới và ghi rõ nguồn/phạm vi; không sửa hoặc giả định đây là fingerprint đã khóa trước đó.

Preprocessing đề xuất dùng CV feature engineering, OneHotEncoder (`handle_unknown=ignore`, `drop=None`, sparse output), numeric và binary passthrough, remainder drop. Encoder/preprocessor phải fit trên Development Set trong lần thực hiện được cấp quyền; không fit trên Test.

## Split metadata

Development Set là outer-train cộng outer-validation theo thứ tự thời gian: 13.915 quan sát từ 2011-01-01 đến 2012-08-07; 585 ngày, 14.040 hourly slots kỳ vọng và 125 giờ thiếu. Test metadata: 3.464 quan sát từ 2012-08-08 đến 2012-12-31; 146 ngày, 3.504 hourly slots kỳ vọng và 40 giờ thiếu. Số giờ thiếu không được nội suy hoặc gán nhu cầu bằng 0. Kiểm tra dataset fingerprint ở bước này chỉ băm bytes của file processed; không parse target.

## Phương pháp và ngân sách được đề xuất

Registry đề xuất cho nhóm xác nhận gồm Global Mean, Hourly Mean, Hour × Workingday Mean và Random Forest Reference. Cả bốn, nếu được xác nhận, sẽ fit trên cùng Development Set và đánh giá trên cùng các observed Test rows. Baseline pair fallback tiếp tục theo contract hiện có: hour × workingday → hourly → global.

Ngân sách kế hoạch là 4 logical fits, 4 prediction calls, 13.856 prediction identities và 8 raw/clipped metric rows. Đây là proposal, không phải quyền thực thi; retry chưa được cấp. Refit authorization và Test-evaluation authorization là hai hợp đồng độc lập, hiện đều `false`.

## Forecast, metrics và success criterion

Protocol là retrospective fixed-origin 24 giờ, một forecast origin lúc 00:00 mỗi ngày, với forecast hour index 0–23. Không cập nhật mô hình bằng Test labels. Weather trong dữ liệu lịch sử là observed weather, không phải forecast weather đã biết tại origin. Gap=0 dựa trên giả định label availability, chưa được xác minh như đặc tính vận hành.

MAE là metric chính; RMSE và R² là metric bổ sung. Báo cáo raw và clipped prediction; clipping là `max(0, raw_prediction)`. Không làm tròn trước khi tính metric; R² không xác định lưu null kèm lý do. Residual là `actual - clipped_prediction`. Success criterion được tính trong lần Test evaluation được cấp quyền: ngưỡng bằng 0,8 lần Hourly Mean Test MAE, rồi tính phần trăm cải thiện theo contract. Không dùng threshold CV hay outer-validation cũ làm threshold Test.

## Integrity và bảo vệ Test

Checkpoint tương lai phải phân biệt synthetic, research refit, research Test prediction, completed operation và failed attempt; ghi method/configuration/data/membership/schema/metric/authorization fingerprints, attempt ID, runtime và payload digest. Ghi file atomic, kiểm tra provenance trước khi đánh dấu complete và chỉ resume khi fingerprints khớp. Timestamp phải lấy từ metadata datetime đã xác minh; integer row positions không phải timestamp. Không ghép chỉ theo thứ tự dòng.

Ở giai đoạn refit, chỉ đọc Development Set. Test target chỉ được ghép sau khi prediction artifact đã được khóa và khi nhóm cấp phép riêng cho Test evaluation. Không tạo Test EDA trước bước đó. Không dùng Test để sửa mô hình, feature, clipping, success criterion hoặc lựa chọn phương pháp.

Báo cáo sau đánh giá có thể gồm metrics, baseline comparison, success criterion, prediction diagnostics, actual-versus-predicted, residual distribution, hourly/demand-level errors, largest errors, paired absolute errors, runtime/complexity và feature importance nếu provenance phù hợp. Không tạo biểu đồ, prediction hay metric Test trong 7G.1.

## Pending decisions và giới hạn

Nhóm cần xác nhận registry bốn phương pháp, Development Set, metric/clipping và success criterion, ngân sách không retry, checkpoint policy, tách biệt hai authorization và các giới hạn observed weather. Academic review do nhóm thực hiện.

Hai PENDING kỹ thuật/học thuật từ trước được giữ nguyên: academic acceptance và provenance của file `.tmp` GB. File `.tmp` là partial-attempt log, được giữ lại, băm để đối chiếu và không dùng làm nghiên cứu hoàn tất. Hồ sơ SHA 7F.3 giải thích 1.047 inherited paths cộng runner được ghi riêng thành 1.048 unique SHA records; 1.042 unchanged + 6 allowed changes = 1.048, không có missing/unexpected paths.

Outer validation từng được dùng ở Bước 6; CV tuning có selection bias; thống kê mô tả toàn bộ dataset đã được xem ở các bước đầu. Dữ liệu là Capital Bikeshare, Washington D.C., 2011–2012; kết quả retrospective không xác nhận weather forecast vận hành, triển khai tại TP.HCM, dự báo 2026–2028 hay điều phối theo trạm. `operational_readiness=false`, `academic_acceptance=false`.

Module metadata-only: `src/final_refit_protocol.py`. Mặc định chỉ in trạng thái; `--prepare-protocol` kiểm chứng metadata và tạo proposal, không có đường gọi fit/predict. Bằng chứng synthetic ở `tests/test_final_refit_protocol.py`; artifacts ở `outputs/final_evaluation/preparation/`.

## Kiểm tra kỹ thuật Bước 7G.1

Module tạo 15 kiểm tra metadata PASS, 0 FAIL; xác nhận nhóm và academic acceptance là 2 PENDING. Synthetic regression suite có 38 pytest items PASS. Toàn suite có 726 passed, 0 failed, 0 skipped; 688 node ID trước bước được bảo toàn, 38 node ID mới, không có node ID bị xóa/đổi. `pip check`: `No broken requirements found`. Test inventory và SHA snapshots nằm trong `outputs/verification/final_evaluation_7g1_*`.

Thực thi nghiên cứu trong bước này: 0 fit, 0 predict, 0 target-Test access, 0 fitted-model exports. Tập Test chỉ được xác minh bằng split metadata đã lưu; SHA dataset được tính trên bytes, không parse CSV.
