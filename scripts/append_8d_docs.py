from pathlib import Path

root = Path(__file__).resolve().parents[1]
updates = {
    "README.md": """\n\n## Bước 8D — Model Interpretation & Feature Importance\n\nĐã tổng hợp saved MDI của final-refit Random Forest Reference: 114 transformed columns được map về 18 parent features, ba family do nhóm xác nhận và cumulative thresholds 50/75/80/90/95%. Tạo 9 PNG mới, tái sử dụng 2 hình đã QA, và mở rộng Notebook 08 từ artifact đã lưu. Không đọc dataset, không nạp model, không fit/predict hoặc chạy phương pháp importance mới. Xem [docs/model_interpretation.md](docs/model_interpretation.md) và `outputs/error_analysis/interpretation/`. Academic acceptance và operational readiness vẫn false.\n""",
    "docs/project_progress.md": """\n\n## Bước 8D — Model Interpretation & Feature Importance\n\nĐã tạo các bảng mô tả MDI từ diagnostics final refit đã lưu của Random Forest Reference. 114 transformed features được đối chiếu với 18 parent features; family grouping và cumulative thresholds 50/75/80/90/95% được nhóm xác nhận cho mô tả, không dùng làm feature selection. Tạo 9 hình mới, tái sử dụng 2 hình đã QA ở 7G.6, và chạy Notebook 08 chỉ đọc artifact. Không đọc dataset, nạp model, fit hoặc predict. Kết quả và giới hạn tại `docs/model_interpretation.md`; academic acceptance và operational readiness vẫn false.\n""",
    "docs/AI_USAGE.md": """\n\n## Hỗ trợ AI — Bước 8D\n\nCodex hỗ trợ tích hợp module tổng hợp Feature Importance từ diagnostics đã lưu, synthetic regression tests, bảng/hình báo cáo, Notebook 08 và kiểm tra provenance. Không truy cập dataset, không nạp mô hình, không fit/predict, không chạy permutation importance/SHAP/PDP/ICE. Nhóm cần tự kiểm chứng mã, đọc bằng chứng và hoàn thiện diễn giải học thuật; các trường student interpretation/reviewer để trống. Chi tiết tại `docs/model_interpretation.md`.\n""",
}
for name, text in updates.items():
    path = root / name
    with path.open("a", encoding="utf-8", newline="") as f:
        f.write(text)
