# Nạp và kiểm tra mô hình ứng dụng — Bước 9B.2

Bước 9B.2 đã dùng authorization DEC12 có phạm vi hẹp để deserialize đúng một lần artifact Random Forest Reference đã final refit ở Bước 7G.3. Mã nạp đi qua `ModelService` và `AuthorizationGuard`; registry, provenance, kích thước, SHA-256 và phiên bản môi trường được kiểm tra trước lần nạp. Các byte được nạp chính là payload vừa được băm. Ledger một lần được ghi trước khi gọi loader, nên lỗi cũng không thể kích hoạt retry.

## Kiểm tra runtime

Sau khi nạp, module chỉ đọc cấu trúc và thuộc tính đã fitted. Nó không gọi `predict`, `transform`, `fit`, `fit_transform` hay `partial_fit`. Pipeline runtime có 11 raw inputs, 18 parent features và 114 transformed features; Random Forest có 100 cây. Configuration, tên feature, category encoder, tree diagnostics và feature importance được đối chiếu với lock và diagnostics đã lưu. Model reference được giải phóng khi kết thúc process.

DEC13 vẫn bị từ chối. Việc nạp thành công không cấp quyền dự đoán; bước sau cần confirmation độc lập. Không có fit/predict nghiên cứu, preprocessing transform, dataset access hoặc API call trong lần kiểm tra này. Synthetic regression tests có hai lần fit trên fixtures tổng hợp và không sử dụng dữ liệu nghiên cứu.

## Giới hạn môi trường và hồ sơ

SciPy 1.18.1 khớp `requirements.txt`; sidecar lịch sử không ghi phiên bản SciPy nên không có so sánh trực tiếp. Ba provenance PENDING kế thừa từ Bước 8 tiếp tục được giữ nguyên. Artifact model không thay đổi SHA-256 trước/sau. Academic acceptance và operational readiness vẫn `false`.

Báo cáo, runtime inspection, comparison tables, execution log và handoff 9B.3 nằm trong `outputs/application/model_service/loading/`. Handoff chỉ ghi nhận lần load đã hoàn tất trong Bước 9B.2; nó không cho phép nạp lại hoặc dự đoán ở bước sau.
