# Đối chiếu hợp đồng đầu vào ứng dụng — Bước 9A.1

## Phạm vi

Đối chiếu metadata đã lưu để chuẩn bị hợp đồng đầu vào canonical cho Random Forest Reference đã khóa. Không sửa hợp đồng lịch sử, CV schema, configuration lock, handoff 8F, final metrics hay model artifact. Không truy cập dataset; model chỉ được kiểm tra SHA-256 trên bytes, không deserialize. Không có fit hoặc predict.

## Kết quả đối chiếu

Hai PENDING từ 9A được xác minh trực tiếp trong check register và giải quyết bằng đối chiếu nguồn có provenance.

- Historical `outputs/preprocessing/prediction_input_contract.json` có 11 raw inputs và 9 engineered candidate features. Hai peak flags là ứng viên lịch sử.
- Configuration lock, confirmed CV schema, final refit protocol, model sidecar và preprocessing diagnostics thống nhất pipeline cuối: 11 raw inputs theo thứ tự khóa, 7 derived features, tổng 18 parent features.
- Hai peak flags không thuộc fitted final pipeline. Hợp đồng lịch sử được giữ nguyên; ứng dụng cung cấp 11 raw columns và pipeline đã fit thực hiện feature engineering.
- Handoff 8F để trống `input_contract.raw_schema` và `prediction_policy`, nhưng tham chiếu CV schema, preprocessing và historical validation contract. Contract bổ sung điền hai trường từ nguồn canonical; handoff 8F không bị sửa.

## Canonical schema

Raw fields theo đúng thứ tự: `season`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`. Bảy trường mã lịch/weather có kiểu `int64`; bốn trường thời tiết liên tục có kiểu `float64`.

Categorical code domains được lưu trong contract: season 1–4, month 1–12, hour 0–23, holiday 0–1, weekday 0–6, workingday 0–1, weathersit 1–4. Biến liên tục phải hữu hạn và giữ normalized source values. Metadata không xác nhận numeric bounds hoặc chuyển đổi đơn vị vật lý, nên contract không tự đặt thêm.

Bảy derived features: `hour_sin`, `hour_cos`, `month_sin`, `month_cos`, `is_weekend`, `day_period`, `hour_workingday`. Feature groups khớp CV schema. Fitted preprocessing metadata ghi 114 transformed columns, CSR float64, OneHotEncoder `handle_unknown=ignore`, numerical và binary passthrough. 114 là thuộc tính của fitted transform, không phải số field người dùng nhập.

Prediction policy từ lock: giữ raw prediction để chẩn đoán và áp dụng `max(0, raw_prediction)`; không làm tròn trước tính toán. Timestamp là metadata riêng, không phải model input. Không đổi đơn vị thời tiết, tự suy season hoặc dùng lịch ngày lễ Việt Nam.

## Bằng chứng và trạng thái

Canonical contract: `outputs/application/preparation/reconciliation/canonical_application_input_contract.json`. Hash nguồn được lưu trong contract và report. Model SHA-256 được đối chiếu với sidecar, refit manifest, handoff 8F, final acceptance và bytes của model. Contract được xác minh từ saved metadata; không có runtime inference.

Kết quả 9A.1: **23 PASS, 0 FAIL, 0 PENDING**. Hai PENDING của 9A được giải quyết bằng supplemental contract, không ghi đè lịch sử. Ba provenance PENDING từ Step 8 được giữ nguyên: `historical_step7_digest_gap`, `gradient_boosting_temporary_log_provenance`, `dataset_fresh_sha_not_reverified`; chúng tiếp tục không chặn chuẩn bị theo handoff 8F.

Handoff bổ sung 9B cho phép chuẩn bị Model Service và review authorization, nhưng không cho phép nạp model hoặc prediction. Academic acceptance và operational readiness vẫn false.

## Giới hạn và quyết định cần nhóm xem xét

Schema reconciliation không xác nhận ý nghĩa vận hành của season/date calendar hoặc tính khả dụng của weather forecast tại origin. Decision register lịch sử được giữ nguyên. Nhóm còn cần xem xét ngôn ngữ/tên và điều hướng UI, đơn vị weather, quy tắc calendar/season, chế độ 1 giờ hay 24 giờ, scenario, export và artifact allowlist/offline. Model loading và demo prediction cần authorization riêng ở bước sau. Student decision, reviewer và rationale không được tự điền.

## Kiểm thử và bảo toàn

`tests/test_application_input_contract_reconciliation.py` có 18 synthetic regression tests về schema/order/type, fingerprints, domains, phân biệt historical 20 candidates với CV18, preprocessing dimensions, provenance, fail-closed readiness, authorization và strict JSON. Full suite đạt **955 passed, 0 failed, 0 skipped**; giữ nguyên 937 node ID cũ và thêm 18. `pip check` sạch.

SHA-256: baseline 1.790 file, 1.787 không đổi, 3 thay đổi tài liệu được phép, 0 thay đổi ngoài phạm vi, 0 thiếu, 16 đường dẫn mới. Dataset không được truy cập; model không deserialize. Fit, predict, model deserialization và dataset access đều bằng 0.
