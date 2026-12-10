# Trang Đánh giá mô hình — Bước 9E

## 1. Mục tiêu và phạm vi

Trang tổng hợp evidence đã lưu từ các bước 6–8 cho nghiên cứu nhu cầu thuê xe đạp theo giờ ở Washington D.C. trong giai đoạn 2011–2012. Trang là phần minh họa học thuật; không phải hệ thống giám sát hay dự báo vận hành.

9E chỉ đọc JSON, CSV aggregate và PNG nằm trong source registry được ghim SHA-256. Registry và scope được kiểm tra trước khi đọc; checksum được xác minh trước parser. Service từ chối source ID lạ, scope sai, đường dẫn không hợp lệ và checksum không khớp. Trang không gọi Model Service.

## 2. Bố cục và dữ liệu

Trang có tám tab: Tổng quan; Baseline và mô hình ban đầu; Cross-validation; Tuning; Lựa chọn; Final Test; Error Analysis; Feature Importance. Bộ lọc metric, family và candidate là Streamlit controls; biểu đồ được dựng từ summary đã kiểm tra. Sáu PNG nghiên cứu đã lưu được nạp theo registry, không tạo lại.

Step 6 hiển thị baseline và initial model metrics cho Train/Validation. Báo cáo Step 6 ghi initial comparison hoàn thành và cho phép mô tả, nhưng academic acceptance và một số model handoff vẫn PENDING; trang giữ nguyên các trạng thái này. CV và tuning Step 7 hiển thị ở scope riêng, không nhập chung với Outer Validation hay Final Test.

Final model là Random Forest Reference theo configuration lock. Bảng schema phân biệt 11 raw, 7 engineered (18 parent tổng cộng) và 114 transformed features. Số transformed feature không phải số trường người dùng nhập. Final Test metrics lấy từ bảng canonical; R² âm của baseline được giữ nguyên và R² được giải thích là hệ số xác định, không phải accuracy.

Error Analysis chỉ dùng summary residual và group đã nghiệm thu, không hiển thị observation. Feature importance dùng MDI family, parent và transformed summaries; đây không phải bằng chứng nhân quả. Tuning summary phân biệt logical candidate/fold evaluation, fit/predict mới và checkpoint/reference reuse theo execution report.

## 3. Hạn chế và phạm vi nghiên cứu

- Kết quả phản ánh dữ liệu lịch sử Washington D.C.; chưa xác minh chuyển giao sang TP. Hồ Chí Minh hoặc dự báo thực tế 2026–2028.
- Thời tiết quan sát hồi cứu không tương đương dự báo thời tiết tại forecast origin; gap bằng 0 dựa trên giả định nhãn khả dụng.
- Outer Validation đã tham gia phát triển; CV tuning có selection bias. Final Test tiếp tục khóa theo protocol đã nghiệm thu.
- MDI không chứng minh quan hệ nhân quả. Tổng lượt thuê theo giờ không cho biết nhu cầu từng trạm hoặc số xe cần điều phối.
- Historical ANA-47 vẫn là FAIL. Incident analytics đã đóng với documented exception chỉ cho giới hạn evidence lịch sử đã xác nhận.
- Chênh lệch metadata 17.379/17.389, Pandas runtime/pin, bốn provenance limitation kế thừa và thiếu browser/screenshot/viewport evidence tiếp tục được ghi nhận.
- Academic acceptance và operational readiness đều false.

## 4. Kiểm thử và runtime

Synthetic tests kiểm tra allowlist, checksum, scope, parser fail-closed, source thiếu, JSON sai, schema stage, Step 6 aggregate và GB tuning execution accounting. AppTest render route với tám tab. Local Streamlit startup/health được kiểm tra tại `127.0.0.1:8502`, sau đó process do 9E tạo đã dừng. Browser navigation, screenshots và viewport matrix chưa được xác minh; AppTest không được coi là bằng chứng responsive.

Full suite dùng `.venv\Scripts\python.exe -m pytest -v --basetemp=.pytest_tmp_codex -p no:cacheprovider`. Test inventory ghi riêng các node ID cũ, node ID mới, missing, pass/fail/skip. `pip check` đạt; runtime Pandas 3.1.1 khác pin 3.0.6 và không được sửa trong 9E.

## 5. Handoff

Handoff 9F chỉ mở phần chuẩn bị trang Demand Prediction. Trang này không cấp quyền load model, prediction hay dataset access. Các trang Future Scenarios và Bike Operations vẫn chưa được tích hợp đầy đủ. Nhóm cần tự review nguồn, hiểu code và hoàn thiện diễn giải học thuật trước khi nghiệm thu học thuật.
