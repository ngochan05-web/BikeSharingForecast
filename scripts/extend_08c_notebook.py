"""Append and execute the read-only Step 8C section in Notebook 08."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/08_error_analysis.ipynb"
MARKER = "## Bước 8C — Temporal và environmental grouped error analysis"


def main() -> None:
    nb = nbformat.read(NOTEBOOK, as_version=4)
    original_sources = [str(cell.source) for cell in nb.cells]
    historical_8b_cell_count = 15
    if len(nb.cells) < historical_8b_cell_count:
        raise RuntimeError("Notebook is missing the confirmed 8B cells")
    old_8b_sources = original_sources[:historical_8b_cell_count]
    if not any(MARKER in str(cell.source) for cell in nb.cells):
        blocks = [
            nbformat.v4.new_markdown_cell(MARKER + "\n\nChỉ đọc artifact phân tích đã lưu. Metadata nguồn đã được giới hạn và truy cập một lần theo authorization 8C; Run All không đọc lại dataset nguồn.") ,
            nbformat.v4.new_code_cell("from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import display, Image\nGOUT = Path('../outputs/error_analysis/grouped')\naccess = json.loads((GOUT / 'metadata_access_execution_log.json').read_text(encoding='utf-8'))\nprint('Metadata rows materialized:', access['metadata_rows_materialized'])\nprint('Target columns materialized:', access['target_columns_materialized'])\nprint('Research fit/predict:', access['research_fit_count'], access['research_predict_count'])\ndisplay(pd.read_csv(GOUT / 'test_metadata_alignment.csv').head())"),
            nbformat.v4.new_markdown_cell("## Sai số theo thời gian và nhóm lịch\nCác metric là mô tả trên giờ Test có quan sát; nhóm dưới 30 có cảnh báo sample size."),
            nbformat.v4.new_code_cell("for name in ['hourly_error_metrics.csv','weekday_error_metrics.csv','workingday_error_metrics.csv','weekend_error_metrics.csv','holiday_error_metrics.csv','peak_hour_error_metrics.csv','day_period_error_metrics.csv','monthly_error_metrics.csv','season_error_metrics.csv','weather_error_metrics.csv','hour_weekday_error_metrics.csv','hour_workingday_error_metrics.csv']:\n    print(name)\n    display(pd.read_csv(GOUT / name).query(\"method_id == 'random_forest_reference'\").head(30))"),
            nbformat.v4.new_markdown_cell("## Biến môi trường và độ bao phủ\nWeather là observed historical weather trong dữ liệu; tương quan chỉ mô tả, không diễn giải nhân quả. Tổng ngày/tháng chỉ tính trên giờ quan sát; không bù giờ thiếu."),
            nbformat.v4.new_code_cell("display(pd.read_csv(GOUT / 'environmental_error_correlations.csv'))\ndisplay(pd.read_csv(GOUT / 'daily_observed_coverage.csv').query(\"method_id == 'random_forest_reference'\").head())\ndisplay(pd.read_csv(GOUT / 'monthly_observed_coverage.csv').query(\"method_id == 'random_forest_reference'\"))"),
            nbformat.v4.new_markdown_cell("## Baseline comparison và underprediction contribution\nResidual dương biểu thị underprediction. Các kết quả Test được giữ ở phạm vi hậu nghiệm."),
            nbformat.v4.new_code_cell("display(pd.read_csv(GOUT / 'grouped_baseline_comparison.csv').query(\"group_analysis in ['hour','workingday','month','weather']\").head(40))\ndisplay(pd.read_csv(GOUT / 'underprediction_contribution.csv').head(30))\ndisplay(pd.read_csv(GOUT / 'extreme_error_case_metadata.csv').head(20))"),
            nbformat.v4.new_markdown_cell("## Biểu đồ temporal và environmental"),
            nbformat.v4.new_code_cell("for path in sorted((GOUT / 'figures').glob('*.png')):\n    print(path.name)\n    display(Image(filename=str(path)))"),
            nbformat.v4.new_markdown_cell("## Technical observation register\nCác trường interpretation/reviewer để trống để nhóm tự hoàn thiện."),
            nbformat.v4.new_code_cell("obs = pd.read_csv(GOUT / 'grouped_error_analysis_observations.csv')\ndisplay(obs[['observation_id','analysis_question','sample_count','evidence_metric','evidence_value','technical_observation','student_interpretation','student_reviewer','academic_review_status']])\nprint('No model fit/predict, tuning, or source dataset read is performed by these cells.')"),
        ]
        nb.cells.extend(blocks)
    else:
        if [str(cell.source) for cell in nb.cells[:len(original_sources)]] != original_sources:
            raise RuntimeError("Previously delivered Notebook 08 source cells changed")
    # Old 8B cell source is held constant by construction; saved outputs are refreshed only by notebook execution.
    source_preserved = [str(cell.source) for cell in nb.cells[:historical_8b_cell_count]] == old_8b_sources
    if not source_preserved:
        raise RuntimeError("Notebook 08 source preservation check failed")
    kernel_name = "bike-step8c-venv"
    kernel_root = Path(tempfile.gettempdir()) / "bike_step8c_kernels"
    kernel_dir = kernel_root / "kernels" / kernel_name
    kernel_dir.mkdir(parents=True, exist_ok=True)
    kernel_spec = {"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                   "display_name": "BikeSharingForecast .venv", "language": "python"}
    (kernel_dir / "kernel.json").write_text(json.dumps(kernel_spec), encoding="utf-8")
    os.environ["JUPYTER_PATH"] = str(kernel_root)
    ipython_dir = Path(tempfile.gettempdir()) / "bike_step8c_ipython"
    ipython_dir.mkdir(parents=True, exist_ok=True)
    os.environ["IPYTHONDIR"] = str(ipython_dir)
    nb.metadata.kernelspec = {"display_name": "BikeSharingForecast .venv", "language": "python", "name": kernel_name}
    executed = NotebookClient(nb, timeout=600, kernel_name=kernel_name, resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()
    nbformat.write(executed, NOTEBOOK)
    code_cells = [cell for cell in executed.cells if cell.cell_type == "code"]
    errors = [cell for cell in code_cells for output in cell.get("outputs", []) if output.output_type == "error"]
    evidence = {"step":"8C","notebook":NOTEBOOK.relative_to(ROOT).as_posix(),"total_cells":len(executed.cells),
                "code_cells":len(code_cells),"code_cells_succeeded":len(code_cells)-len(errors),"code_cells_failed":len(errors),
                "8B_source_cells_preserved":source_preserved,"previous_step8b_cell_count":historical_8b_cell_count,
                "step8c_appended_cell_count":len(executed.cells)-historical_8b_cell_count,"source_dataset_read_by_8C_cells":False,
                "research_fit_count":0,"research_predict_count":0,"academic_acceptance":False}
    Path(ROOT / "outputs/error_analysis/grouped/notebook_execution_evidence.json").write_text(json.dumps(evidence,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(evidence,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
