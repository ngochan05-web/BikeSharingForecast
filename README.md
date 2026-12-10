# BikeFlow AI

## 1. Giới thiệu

**Đề tài:** Dự đoán nhu cầu thuê xe đạp công cộng (UCI Bike Sharing)  
**Ứng dụng minh họa:** BikeFlow AI  
**Học phần:** Lập trình cho Trí tuệ nhân tạo và Khoa học dữ liệu

Dự án phân tích dữ liệu thuê xe theo giờ tại Washington D.C. và xây dựng mô hình ước lượng tổng lượt thuê trong một giờ. Ứng dụng Streamlit trình bày kết quả nghiên cứu và minh họa dự đoán trên các điều kiện đầu vào do người dùng chọn.

## 2. Mục tiêu

- Khảo sát mối liên hệ giữa nhu cầu thuê xe với thời gian, lịch và thời tiết.
- Xây dựng mô hình dự đoán tổng lượt thuê theo giờ.
- So sánh mô hình học máy với các baseline.
- Trình bày dữ liệu, kết quả đánh giá và dự đoán minh họa trên BikeFlow AI.

## 3. Bộ dữ liệu

| Thuộc tính | Thông tin |
|---|---|
| Bộ dữ liệu | UCI Bike Sharing Dataset |
| Phạm vi | Washington D.C., Hoa Kỳ |
| Thời gian | 2011–2012 |
| Tệp theo giờ | `hour.csv` |
| Kích thước theo summary đã nghiệm thu | 17.379 dòng, 17 cột |
| Biến mục tiêu | `cnt` — tổng lượt thuê trong giờ |

Các đầu vào chính gồm thông tin thời gian và lịch, tình trạng thời tiết, nhiệt độ, độ ẩm và tốc độ gió. `casual` và `registered` không được dùng làm đầu vào vì chúng là thành phần tạo nên `cnt`.

Kiểm kê trực tiếp xác nhận 17.379 dòng dữ liệu theo giờ, chưa tính header.

Nguồn chính thức: [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset).

## 4. Công nghệ

Các phiên bản dưới đây được đọc từ môi trường dự án:

- Python 3.13.7
- Pandas 3.1.1, NumPy 2.5.5
- Matplotlib 3.11.2, Seaborn 0.13.2, Plotly 7.2.0
- Scikit-learn 1.9.1, Joblib 1.6.0
- Streamlit 1.67.0
- JupyterLab 4.6.6

## 5. Phương pháp

1. **Xác định bài toán:** hồi quy tổng lượt thuê `cnt` theo giờ; dùng MAE làm thước đo chính.
2. **Tìm hiểu và làm sạch dữ liệu:** kiểm tra cấu trúc, kiểu dữ liệu và chất lượng; giữ riêng các giờ không có quan sát, không xem đó là nhu cầu bằng 0.
3. **EDA:** khảo sát xu hướng theo giờ, lịch và thời tiết trong phạm vi phân tích đã xác định.
4. **Chuẩn bị đặc trưng:** xây dựng đặc trưng thời gian, lịch và môi trường; loại các biến gây rò rỉ mục tiêu.
5. **Tiền xử lý:** dùng Pipeline và ColumnTransformer; học các bước tiền xử lý trên phần huấn luyện tương ứng.
6. **Huấn luyện và so sánh:** đánh giá baseline, Linear Regression, Random Forest và Gradient Boosting theo các giai đoạn nghiên cứu.
7. **Đánh giá:** chia dữ liệu theo thời gian, dùng kiểm định chéo theo chuỗi thời gian và giữ Final Test cho đánh giá cuối. Các cấu hình dùng seed 42 khi phù hợp.
8. **Phân tích và minh họa:** xem xét sai số, giới hạn nghiên cứu và tích hợp các kết quả đã lưu vào ứng dụng Streamlit.

## 6. Kết quả thực nghiệm

Mô hình được chọn là **Random Forest Reference** với 100 cây. Bảng sau chỉ thể hiện kết quả **Final Test trên 3.464 quan sát**; không trộn kết quả Validation hoặc Cross-validation.

| Phương pháp | MAE (lượt/giờ) | RMSE (lượt/giờ) | R² |
|---|---:|---:|---:|
| Global Mean | 174.722257 | 232.142978 | -0.110865 |
| Hourly Mean | 113.450937 | 166.990418 | 0.425178 |
| Hour × Workingday Mean | 101.181910 | 144.516371 | 0.569489 |
| **Random Forest Reference** | **86.259093** | **123.083460** | **0.687716** |

MAE là sai lệch tuyệt đối trung bình, dễ diễn giải theo lượt thuê mỗi giờ. RMSE phạt sai lệch lớn mạnh hơn. R² mô tả mức độ phù hợp của mô hình so với biến thiên của mục tiêu; đây không phải tỷ lệ dự đoán chính xác.

Random Forest Reference giảm MAE **23.967933%** so với Hourly Mean trên cùng Final Test. Linear Regression và Gradient Boosting có kết quả ở các giai đoạn đánh giá khác; chúng không được đưa vào bảng Final Test này.

## 7. Ứng dụng BikeFlow AI

Năm trang đang hoạt động:

- **Dashboard:** tổng quan dữ liệu và kết quả nghiên cứu.
- **Dataset:** chất lượng dữ liệu, các tập thời gian và đặc trưng.
- **Data Analytics:** phân tích khám phá đã lưu.
- **Model Evaluation:** so sánh các kết quả đánh giá.
- **Demand Prediction:** dự đoán một giờ hoặc 24 giờ, xem biểu đồ và tải CSV.

Dự đoán ứng dụng là minh họa theo đầu vào giả định, không có giá trị thực tế được quan sát để tính độ chính xác.

## 8. Cấu trúc dự án

```text
BikeSharingForecast/
├── app.py
├── bikeflow_app/       # giao diện và dịch vụ ứng dụng
├── src/                # mã nghiên cứu và xử lý
├── data/               # dữ liệu nguồn và dữ liệu xử lý
├── notebooks/          # notebook nghiên cứu 01–08
├── outputs/            # kết quả nghiên cứu và model đã lưu
├── docs/               # tài liệu dự án
├── document/           # hướng dẫn đồ án của học phần
├── tests/              # kiểm thử
├── requirements.txt
└── README.md
```

## 9. Cài đặt và sử dụng

### Yêu cầu

Dự án được kiểm tra với Python 3.13.7 trên Windows. Khi sao chép dự án, giữ dữ liệu tại `data/raw/hour.csv` và model đã lưu tại `outputs/final_evaluation/refit/models/random_forest_reference.joblib`; hai tệp này đang có trong workspace. Ứng dụng dùng model đã lưu, không cần huấn luyện lại hoặc tải model lên. Nếu artifact cần thiết bị thiếu hoặc không khớp kiểm tra toàn vẹn, chức năng liên quan sẽ từ chối chạy.

### Clone và tải model với Git LFS

Cài Git LFS cho Windows, sau đó mở PowerShell:

```powershell
git lfs version
git lfs install
git clone https://github.com/ngochan05-web/BikeSharingForecast.git
cd BikeSharingForecast
git lfs pull --include="outputs/final_evaluation/refit/models/random_forest_reference.joblib"
Get-FileHash outputs/final_evaluation/refit/models/random_forest_reference.joblib -Algorithm SHA256
```

SHA-256 phải là `0b18ee6c8ad958e522247d74228028d1e4abf4e542e3daa93d89f9365d46676a`. Nếu chỉ có con trỏ Git LFS, cần tải model trước khi vào trang Dự đoán nhu cầu. Giữ nguyên byte của dữ liệu và các artifact có checksum.

### Tạo môi trường và cài thư viện

Dùng đúng Python **3.13.7** trên Windows. Runtime kiểm phiên bản Python, scikit-learn, NumPy, Pandas và Joblib theo sidecar. Requirements có `pywinpty`; Linux và macOS chưa được kiểm tra. Mở PowerShell tại thư mục dự án:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Chạy website

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Mở [http://localhost:8501](http://localhost:8501) trong trình duyệt. Nếu cổng mặc định đang được sử dụng, Streamlit có thể chọn cổng khác và hiển thị địa chỉ trong Terminal.

### Mở notebook nghiên cứu

Sau khi chuẩn bị dữ liệu theo cấu trúc dự án, chạy:

```powershell
.\.venv\Scripts\python.exe -m jupyter lab
```

Mở tám notebook theo thứ tự từ `01_data_understanding.ipynb` đến `08_error_analysis.ipynb` để xem output đã lưu. Notebook 05 dùng Python 3.13.7. Phần Gradient Boosting ban đầu của notebook 05 cần sáu tệp chưa có bản xác minh để phân phối: `gradient_boosting_report.json`, `gradient_boosting_metrics.csv`, `gradient_boosting_baseline_comparison.csv`, `gradient_boosting_model_comparison.csv`, `gradient_boosting_prediction_diagnostics.csv` và `gradient_boosting_generalization_diagnostics.csv` trong `outputs/models/gradient_boosting/`. Output lịch sử được giữ. Các bước CV, tuning và Final Test có phạm vi riêng. Đọc điều kiện trong runner trước khi chạy lại các bước nghiên cứu.

### Dùng Demo và tải CSV

Menu bên trái có Tổng quan, Dữ liệu, Phân tích dữ liệu, Đánh giá mô hình và Dự đoán nhu cầu. Trong Dự đoán nhu cầu, chọn một giờ hoặc cả ngày, nhập lịch và kịch bản thời tiết rồi bấm Dự đoán. Chế độ cả ngày hiển thị 24 giá trị và biểu đồ. Nút tải CSV ở phía dưới kết quả.

### Kiểm thử

Chạy từ thư mục gốc, ưu tiên trên một bản clone riêng:

```powershell
.\.venv\Scripts\python.exe -m pip check
New-Item -ItemType Directory -Force .pytest_tmp | Out-Null
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider --basetemp ".pytest_tmp/run-$(New-Guid)" tests/test_application_dashboard_9d1.py tests/test_application_dataset_9d2.py tests/test_application_analytics_9d3.py tests/test_application_model_evaluation_9e.py tests/test_application_demand_prediction_9f1.py tests/test_application_integration_9d4.py
```

Xem [biên bản toàn vẹn bản nộp](docs/submission_integrity_report.md) để phân biệt bằng chứng lịch sử và runtime đã khử định danh.

## 10. Hạn chế

- Dữ liệu phản ánh Washington D.C. trong giai đoạn 2011–2012, không đại diện cho điều kiện hiện tại hoặc địa điểm khác.
- Dự đoán trên ứng dụng dùng điều kiện giả định; chưa được xác minh bằng dữ liệu vận hành mới hoặc tại Việt Nam.
- Các lựa chọn nhiệt độ và gió của giao diện dùng mức tương đối vì công thức/đơn vị quy đổi chưa thống nhất trong tài liệu dự án.
- Có thể nghiên cứu tiếp khi có dữ liệu mới và nguồn thời tiết phù hợp; ứng dụng hiện tại không lấy dự báo thời tiết thực tế.

## 11. Nguồn dữ liệu và sử dụng AI

Trích dẫn bộ dữ liệu: Hadi Fanaee-T (2013), *Bike Sharing* [Dataset], UCI Machine Learning Repository, [DOI: 10.24432/C5W894](https://doi.org/10.24432/C5W894). Giấy phép: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

ChatGPT/Codex được dùng để hỗ trợ rà soát, sửa mã, kiểm thử và biên soạn tài liệu. Nhóm cần tự kiểm tra, hiểu và có khả năng giải thích mã nguồn, lựa chọn phương pháp và kết quả. Nhật ký chi tiết: [docs/AI_USAGE.md](docs/AI_USAGE.md).
