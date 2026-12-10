from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
updates = {
    "README.md": "\n## Bước 8C — Phân tích sai số theo nhóm\n\nArtifact grouped error analysis, metadata provenance, biểu đồ và báo cáo nằm tại `outputs/error_analysis/grouped/`; mô tả kỹ thuật ở `docs/grouped_error_analysis.md`. Phân tích dùng frozen 8B predictions và metadata-only scope đã được nhóm xác nhận; không có fit/predict mới, không đọc target từ dataset nguồn và không mở lại lựa chọn mô hình.\n",
    "docs/project_progress.md": "\n## Bước 8C — Temporal & environmental error analysis\n\nĐã triển khai phân tích mô tả theo giờ, lịch, peak window đã khóa, tháng, season/weather code, các biến môi trường normalized, coverage ngày/tháng và so sánh baseline trên frozen Test artifacts. Metadata-only access được người dùng xác nhận, giới hạn đúng 13 cột metadata; quét 17.379 hàng vật lý theo chunk, giữ 3.464 hàng khớp `row_identifier + timestamp`; không đọc `cnt`, `casual`, `registered`. Kết quả, 15 biểu đồ, Notebook 08, kiểm thử và provenance ở `outputs/error_analysis/grouped/`. Trạng thái học thuật và vận hành vẫn false.\n",
    "docs/AI_USAGE.md": "\n## Hỗ trợ AI tại Bước 8C\n\nCodex hỗ trợ xây module grouped error analysis, kiểm soát metadata-only authorization, tạo bảng/biểu đồ và mở rộng Notebook 08 chỉ đọc artifact, bổ sung synthetic regression tests, kiểm tra integrity và ghi tài liệu. Metadata nguồn chỉ được truy cập sau xác nhận rõ của nhóm, theo allowlist 13 cột và đúng 3.464 Test identities; target columns không được đọc. Không có research fit/predict, refit, tuning hoặc đánh giá mô hình mới. Nhóm cần tự kiểm chứng nguồn, giải thích code/kết quả, hoàn thiện student observations và nhận định học thuật; `academic_acceptance=false`.\n",
}
for relative, text in updates.items():
    path = ROOT / relative
    current = path.read_text(encoding="utf-8")
    marker = "## Bước 8C" if relative != "docs/AI_USAGE.md" else "## Hỗ trợ AI tại Bước 8C"
    if marker not in current:
        with path.open("a", encoding="utf-8", newline="") as stream:
            stream.write(text)
