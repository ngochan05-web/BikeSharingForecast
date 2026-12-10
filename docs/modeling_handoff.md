# Bàn giao kỹ thuật cho giai đoạn mô hình hóa

Tài liệu này mô tả các API đã tồn tại sau Bước 5. Đây không phải hướng dẫn chọn mô hình thay nhóm và không ghi kết quả huấn luyện.

## Nạp và chia dữ liệu

```python
import pandas as pd
from src.config import CLEANED_HOUR_DATA_PATH, EDA_SCOPE_PATH
from src.data_splitting import load_temporal_boundaries, split_data_by_time, separate_features_target

cleaned = pd.read_csv(CLEANED_HOUR_DATA_PATH, parse_dates=["dteday", "timestamp"])
boundaries = load_temporal_boundaries(EDA_SCOPE_PATH)
splits = split_data_by_time(cleaned, boundaries)
parts = separate_features_target(splits)
X_train = parts["train"]["X"]
y_train = parts["train"]["y"]
```

`separate_features_target()` trả về mapping theo `train`, `validation`, `test`; mỗi phần có `X` (DataFrame 11 cột allowlist), `y` (Series `cnt`) và `metadata` riêng. Không đưa `casual`/`registered` vào X; `instant` là định danh, `yr` không phù hợp ngoại suy, còn `dteday`/`timestamp` được giữ ngoài ma trận.

## Pipeline tiền xử lý

```python
from src.preprocessing_pipeline import (
    create_linear_preprocessing_pipeline,
    create_tree_preprocessing_pipeline,
)

linear_pipeline = create_linear_preprocessing_pipeline()  # mới, chưa fit
tree_pipeline = create_tree_preprocessing_pipeline()      # mới, chưa fit
```

Hai factory nhận ma trận X gốc gồm 11 cột; Pipeline tích hợp Feature Engineering 20 cột, One-Hot và ColumnTransformer. Nhánh linear scale các biến số; nhánh tree truyền biến số qua. Không có estimator hồi quy trong các Pipeline này.

Khi đánh giá theo thời gian, tạo/clone một Pipeline mới cho từng fold và fit đúng X_train của fold đó. Đừng dùng ma trận transformed hoặc encoder/scaler đã fit trên toàn train cho cross-validation. Chỉ transform validation/test sau khi hoàn tất fit trong quy trình đánh giá đã được nhóm thiết kế; test dành cho đánh giá cuối cùng, không chọn đặc trưng/siêu tham số.

## Còn chờ nhóm

Nhóm cần rà soát 20 ứng viên trong `outputs/preprocessing/feature_decision_register.csv`, lựa chọn các phương án so sánh ở giai đoạn tiếp theo, xác minh điều kiện dữ liệu thời tiết tương lai và xác nhận yêu cầu của giảng viên. Chưa có mô hình hay metric nào được tạo tại Bước 5.
