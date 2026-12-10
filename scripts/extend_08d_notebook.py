"""Append and execute the artifact-only Step 8D interpretation section."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/08_error_analysis.ipynb"
OUT = ROOT / "outputs/error_analysis/interpretation"
MARKER = "# Bước 8D — Model interpretation và feature importance"


def main() -> None:
    nb = nbformat.read(NOTEBOOK, as_version=4)
    before_sources = [str(c.source) for c in nb.cells]
    before_count = len(nb.cells)
    historical_cells = 27
    if before_count < historical_cells:
        raise RuntimeError("Notebook 08 does not contain the verified 8B/8C prefix")
    prefix = before_sources[:historical_cells]
    if not any(MARKER in source for source in before_sources):
        blocks = [
            nbformat.v4.new_markdown_cell(f"{MARKER}\n\nĐọc các bảng importance và diagnostics đã lưu từ final refit Random Forest Reference. Notebook không đọc dataset, không nạp model và không gọi fit/predict."),
            nbformat.v4.new_code_cell("from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import display, Image\nIOUT = Path('../outputs/error_analysis/interpretation')\nprotocol = json.loads((IOUT / 'model_interpretation_protocol_confirmation.json').read_text(encoding='utf-8'))\nreport = json.loads((IOUT / 'model_interpretation_report.json').read_text(encoding='utf-8'))\nprint('Model:', report['model']['method_id'])\nprint('Configuration fingerprint:', report['model']['configuration_fingerprint'])\nprint('Development refit; saved importance only:', report['source_scope'])\nprint('Research fit/predict/deserialization/dataset access:', report['flags'])\ndisplay(pd.read_csv(IOUT / 'feature_importance_source_registry.csv'))"),
            nbformat.v4.new_markdown_cell("## Transformed features\nImportance đã lưu được ghép theo index và structured parent mapping; không suy ra parent bằng cách tách tên one-hot."),
            nbformat.v4.new_code_cell("transformed = pd.read_csv(IOUT / 'transformed_feature_importance.csv')\ndisplay(transformed.head(10)[['rank','transformed_feature_index','transformed_feature_name','parent_feature','transformer_group','importance','importance_percent','cumulative_importance']])\nprint('Total transformed columns:', len(transformed))"),
            nbformat.v4.new_markdown_cell("## Parent feature và family summaries\nCác nhóm family được xác nhận cho mô tả trong Bước 8D. Importance không biểu thị chiều tác động hoặc quan hệ nhân quả."),
            nbformat.v4.new_code_cell("display(pd.read_csv(IOUT / 'grouped_feature_importance.csv'))\ndisplay(pd.read_csv(IOUT / 'feature_family_importance.csv'))\ndisplay(pd.read_csv(IOUT / 'original_engineered_importance.csv'))\ndisplay(pd.read_csv(IOUT / 'preprocessing_type_importance.csv'))"),
            nbformat.v4.new_markdown_cell("## Importance tích lũy\nCác ngưỡng chỉ mô tả mức tập trung importance; đây không phải ngưỡng chọn hoặc loại đặc trưng."),
            nbformat.v4.new_code_cell("display(pd.read_csv(IOUT / 'importance_concentration_summary.csv'))\nfor name in ['06_cumulative_transformed_importance.png','07_cumulative_grouped_importance.png']:\n    display(Image(filename=str(IOUT / 'figures' / name)))"),
            nbformat.v4.new_markdown_cell("## Complexity và bối cảnh EDA / sai số\nCác giá trị EDA lấy từ bảng đã lưu trên outer-train; metrics lỗi là bối cảnh từ Final Test đã khóa, không phải attribution theo đặc trưng."),
            nbformat.v4.new_code_cell("display(pd.read_csv(IOUT / 'model_complexity_summary.csv'))\ndisplay(pd.read_csv(IOUT / 'feature_importance_eda_context.csv'))\ndisplay(pd.read_csv(IOUT / 'importance_error_context.csv'))"),
            nbformat.v4.new_markdown_cell("## Figures đã lưu\nHai biểu đồ 7G.5 được tái sử dụng theo manifest đã xem ở nghiệm thu 7G.6; các biểu đồ còn lại được tạo từ bảng importance và tree diagnostics đã lưu."),
            nbformat.v4.new_code_cell("figures = pd.read_csv(IOUT / 'model_interpretation_figure_manifest.csv')\ndisplay(figures[['figure_id','title','status','visual_review_status','path']])\nfor _, row in figures.iterrows():\n    display(Image(filename=str(Path('../') / row.path)))"),
            nbformat.v4.new_markdown_cell("## Giới hạn MDI và nhóm tự diễn giải\nMDI chỉ mô tả cách cây trong mô hình đã fit sử dụng đặc trưng. Nó không nêu chiều tác động, quan hệ nhân quả, đóng góp cho một dự đoán riêng hoặc mức giảm lỗi khi bỏ đặc trưng. Đặc trưng tương quan có thể chia sẻ importance. Các trường student interpretation/reviewer tiếp tục để trống."),
            nbformat.v4.new_code_cell("observations = pd.read_csv(IOUT / 'model_interpretation_observations.csv')\ndisplay(observations[['observation_id','analysis_question','feature_or_family','evidence_metric','evidence_value','technical_observation','interpretation_limitation','student_interpretation','student_reviewer','academic_review_status']])\nprint('No model load, fit, predict, dataset access, permutation importance, or SHAP was performed.')"),
        ]
        nb.cells.extend(blocks)
    if [str(c.source) for c in nb.cells[:historical_cells]] != prefix:
        raise RuntimeError("The previously verified 8B/8C notebook source prefix changed")
    # Defend against accidentally adding executable research operations in the new section.
    added_code = [str(c.source) for c in nb.cells[before_count:] if c.cell_type == "code"]
    if any(token in "\n".join(added_code).lower() for token in (".fit(", ".predict(", "joblib.load", "read_csv('../data/", "hour_cleaned.csv")):
        raise RuntimeError("The 8D notebook contains a forbidden model or dataset access operation")

    kernel_name = "bike-step8d-venv"
    kernel_root = Path(tempfile.gettempdir()) / "bike_step8d_kernels"
    kernel_dir = kernel_root / "kernels" / kernel_name
    kernel_dir.mkdir(parents=True, exist_ok=True)
    (kernel_dir / "kernel.json").write_text(json.dumps({"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                                                        "display_name": "BikeSharingForecast .venv", "language": "python"}), encoding="utf-8")
    os.environ["JUPYTER_PATH"] = str(kernel_root)
    ipython_dir = Path(tempfile.gettempdir()) / "bike_step8d_ipython"
    ipython_dir.mkdir(parents=True, exist_ok=True)
    os.environ["IPYTHONDIR"] = str(ipython_dir)
    nb.metadata.kernelspec = {"display_name": "BikeSharingForecast .venv", "language": "python", "name": kernel_name}
    executed = NotebookClient(nb, timeout=600, kernel_name=kernel_name, resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()
    nbformat.write(executed, NOTEBOOK)
    code = [c for c in executed.cells if c.cell_type == "code"]
    errors = [o for c in code for o in c.get("outputs", []) if o.output_type == "error"]
    evidence = {"step": "8D", "notebook": NOTEBOOK.relative_to(ROOT).as_posix(), "total_cells": len(executed.cells),
                "code_cells": len(code), "code_cells_succeeded": len(code) - len(errors), "code_cells_failed": len(errors),
                "prior_8b_8c_cell_count": historical_cells, "prior_8b_8c_source_prefix_preserved": True,
                "step8d_appended_cell_count": len(executed.cells) - before_count,
                "notebook_reads_saved_interpretation_artifacts_only": True, "research_fit_count": 0,
                "research_predict_count": 0, "model_deserialization_count": 0, "dataset_access_count": 0,
                "academic_acceptance": False}
    (OUT / "model_interpretation_notebook_execution.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if errors:
        raise RuntimeError(f"Notebook code cell failure(s): {len(errors)}")
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
