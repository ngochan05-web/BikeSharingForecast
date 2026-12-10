# Bước 7G.5 — Báo cáo và trực quan hóa đánh giá cuối

## Phạm vi

Bước này tổng hợp các artifact đã lưu của Bước 7G.4. Module chỉ đọc báo cáo, prediction đã đóng băng, actual đã lưu và diagnostics của Development. Module không đọc lại dataset nguồn hoặc target Test, không nạp model artifact, không fit/predict, không refit và không chạy lại CV hay tuning.

Mô hình đã khóa và đánh giá là Random Forest Reference; ba Baseline được giữ làm đối chứng. Bước 7G.5 không thay đổi lựa chọn mô hình.

## Kết quả Final Test

Tập Test có 3.464 giờ quan sát trong giai đoạn 2012-08-08 00:00 đến 2012-12-31 23:00. Có 3.504 vị trí giờ theo lịch và 40 giờ thiếu tự nhiên; không nội suy hoặc điền giá trị. Tám hàng metric (raw và clipped cho bốn phương pháp) được tính lại từ actual và predictions đã lưu. Sai khác số học lớn nhất so với báo cáo 7G.4 là 0.

| Phương pháp | MAE clipped | RMSE clipped | R² clipped |
|---|---:|---:|---:|
| Global Mean | 174.722257 | 232.142978 | -0.110865 |
| Hourly Mean | 113.450937 | 166.990418 | 0.425178 |
| Hour × Workingday Mean | 101.181910 | 144.516371 | 0.569489 |
| Random Forest Reference | 86.259093 | 123.083460 | 0.687716 |

Ngưỡng giảm MAE 20% được tính từ Hourly Mean của chính Test: MAE mục tiêu 90.760750. Random Forest Reference có MAE thấp hơn ngưỡng này; mức giảm so với Hourly Mean là 23.967933%. Đây là báo cáo mô tả theo tiêu chí đã đặt trước, không thay thế phần nhận định của nhóm.

## Bảng và hình

Các bảng CSV trong `outputs/final_evaluation/reporting/` tóm tắt metric, clipping, cải thiện Baseline, so sánh qua giai đoạn, phân bố dự đoán/sai số, hiệu năng theo giờ/ngày/tháng/ngày lịch, feature importance, runtime, độ phức tạp cây và coverage thời gian. Có 28 hình PNG, 300 DPI, nền trắng; các giờ thiếu không được nối hoặc nội suy. Biểu đồ feature importance là impurity-based, không phải tác động nhân quả. Tháng 8/2012 là giai đoạn một phần của Test. Runtime dự đoán batch không được diễn giải thành độ trễ vận hành.

Hình đã được rà soát bằng contact sheet và mở riêng các hình cần kiểm tra chi tiết. Bằng chứng được ghi trong `final_visual_review_register.csv`; checksum hiện hành nằm trong figure manifest và artifact manifest.

## Notebook và kiểm thử

`notebooks/07_final_test_evaluation.ipynb` có 16 cell, gồm 7 code cell. Notebook chỉ đọc reporting artifacts; không load model, fit, predict hoặc đọc lại Test target. Notebook được chạy bằng Python trong `.venv`; không có cell lỗi.

Synthetic regression tests kiểm tra alignment, clipping, metric recomputation, ngưỡng thành công, coverage thời gian và importance alignment. Kết quả pytest và node inventory được lưu riêng tại `outputs/verification/`.

## Giới hạn và trạng thái

Kết quả mô tả Capital Bikeshare ở Washington, D.C. giai đoạn 2011–2012, không xác nhận dự báo vận hành, thời tiết dự báo, địa điểm Việt Nam hay giai đoạn 2026–2028. Outer validation đã được quan sát ở Bước 6; CV tuning có selection bias. Historical SHA coverage limitation của hai snapshot 7F được giữ nguyên và bảo vệ từ snapshot 7G.5 trở đi; không có digest lịch sử trước đó để khẳng định hồi cứu. Provenance file `.tmp` của Gradient Boosting vẫn là mục PENDING không chặn reporting.

Kỹ thuật reporting hoàn tất khi các kiểm tra nguồn, metric, hình và notebook đạt. `academic_acceptance=false` và `operational_readiness=false`; nhóm cần tự rà soát và viết nhận định học thuật.
