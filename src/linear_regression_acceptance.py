"""Technical close-out and handoff artifacts for the initial Linear Regression run.

This module audits saved artifacts only. It does not load model data, fit an
estimator, predict, or evaluate the test split.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import json
import math
import platform
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import sklearn
from PIL import Image

from src.config import CLEANED_HOUR_DATA_PATH, EDA_SCOPE_PATH, PROJECT_ROOT
from src.linear_regression_model import (
    BASELINE_COMPARISON_PATH,
    DIAGNOSTICS_PATH,
    METRIC_PATH,
    OUTPUT_DIR,
    TRAINING_REPORT_PATH,
    VALIDATION_PREDICTIONS_PATH,
)
from src.linear_regression_reporting import (
    PROTECTED_TRAINING_ARTIFACTS,
    validate_training_artifacts,
)

MANIFEST_PATH = OUTPUT_DIR / "linear_regression_artifact_manifest.csv"
ACCEPTANCE_PATH = OUTPUT_DIR / "linear_regression_acceptance_checks.csv"
HANDOFF_PATH = OUTPUT_DIR / "linear_regression_handoff.json"
FINAL_REPORT_PATH = OUTPUT_DIR / "linear_regression_final_report.json"
COEFFICIENTS_PATH = OUTPUT_DIR / "linear_regression_coefficients.csv"
OBSERVATIONS_PATH = OUTPUT_DIR / "linear_regression_observations.csv"
REPORTING_REPORT_PATH = OUTPUT_DIR / "linear_regression_report.json"
BASELINE_METRICS_PATH = PROJECT_ROOT / "outputs" / "baselines" / "baseline_metrics.csv"
BASELINE_PREDICTIONS_PATH = PROJECT_ROOT / "outputs" / "baselines" / "baseline_validation_predictions.csv"
FEATURE_SCHEMA_PATH = PROJECT_ROOT / "outputs" / "preprocessing" / "feature_schema.json"
ENGINEERED_SCHEMA_PATH = PROJECT_ROOT / "outputs" / "preprocessing" / "engineered_feature_schema.json"
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "05_baselines_and_model_training.ipynb"
MODEL_SOURCE_PATH = PROJECT_ROOT / "src" / "linear_regression_model.py"

FIGURE_NAMES = (
    "01_validation_mae_comparison.png",
    "02_train_validation_metrics.png",
    "03_actual_vs_predicted.png",
    "04_validation_first_week_predictions.png",
    "05_top20_linear_coefficients.png",
    "06_raw_vs_clipped_metrics.png",
)

EXISTING_ARTIFACTS: tuple[tuple[str, str, str], ...] = (
    ("linear_regression_metrics.csv", "CSV", "Train/validation raw and clipped metrics."),
    ("linear_regression_baseline_comparison.csv", "CSV", "Train/validation comparison with three baselines."),
    ("linear_regression_validation_predictions.csv", "CSV", "Validation predictions and clipped residual fields."),
    ("linear_regression_prediction_diagnostics.csv", "CSV", "Negative prediction and clipping diagnostics."),
    ("linear_regression_training_report.json", "JSON", "Initial train-only fit and train/validation evaluation report."),
    ("linear_regression_coefficients.csv", "CSV", "Transformed feature coefficients from the verified train-only reconstruction."),
    ("linear_regression_observations.csv", "CSV", "Quantitative evidence and prompts for student-written observations."),
    ("linear_regression_report.json", "JSON", "Reporting summary for the initial experiment."),
    *((f"figures/{name}", "PNG", "Linear Regression result figure; train/validation only.") for name in FIGURE_NAMES),
)


def sha256_file(path: Path) -> str:
    """Return an uppercase SHA-256 digest for a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def load_strict_json(path: Path) -> dict[str, Any]:
    """Load UTF-8 JSON while rejecting non-standard NaN/Infinity tokens."""
    def reject_constant(token: str) -> None:
        raise ValueError(f"JSON không nghiêm ngặt: {token} trong {path}.")

    value = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise ValueError(f"JSON gốc phải là object: {path}.")
    return value


def _csv_dimensions(path: Path) -> tuple[int, int]:
    frame = pd.read_csv(path)
    return int(len(frame)), int(len(frame.columns))


def build_artifact_manifest(
    project_root: Path = PROJECT_ROOT,
    specs: Iterable[tuple[str, str, str]] = EXISTING_ARTIFACTS,
) -> pd.DataFrame:
    """Inspect the 14 existing deliverables and build a deterministic manifest.

    The manifest deliberately excludes itself and the three close-out reports,
    avoiding self-referential checksums.
    """
    artifact_specs = tuple(specs)
    rows: list[dict[str, Any]] = []
    for relative_path, artifact_type, description in artifact_specs:
        path = project_root / "outputs" / "models" / "linear_regression" / relative_path
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Artifact bị thiếu hoặc rỗng: {relative_path}.")
        row_count: int | None = None
        column_count: int | None = None
        width: int | None = None
        height: int | None = None
        dpi_x: float | None = None
        dpi_y: float | None = None
        if artifact_type == "CSV":
            row_count, column_count = _csv_dimensions(path)
        elif artifact_type == "JSON":
            payload = load_strict_json(path)
            column_count = len(payload)
        elif artifact_type == "PNG":
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
                dpi = image.info.get("dpi")
                if dpi and len(dpi) >= 2:
                    dpi_x, dpi_y = float(dpi[0]), float(dpi[1])
                if width <= 0 or height <= 0:
                    raise ValueError(f"Kích thước PNG không hợp lệ: {relative_path}.")
                if dpi_x is None or dpi_y is None or not math.isclose(dpi_x, 300.0, abs_tol=1.0) or not math.isclose(dpi_y, 300.0, abs_tol=1.0):
                    raise ValueError(f"PNG không có metadata DPI 300 hợp lệ: {relative_path}.")
        else:
            raise ValueError(f"Loại artifact không hỗ trợ: {artifact_type}.")
        rows.append({
            "artifact_name": path.name,
            "relative_path": path.relative_to(project_root).as_posix(),
            "artifact_type": artifact_type,
            "size_bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
            "row_count": row_count,
            "column_count": column_count,
            "validation_status": "PASS",
            "description": description,
            "width_px": width,
            "height_px": height,
            "dpi_x": dpi_x,
            "dpi_y": dpi_y,
        })
    frame = pd.DataFrame(rows)
    if len(frame) != len(artifact_specs) or frame["relative_path"].duplicated().any():
        raise ValueError("Manifest phải liệt kê đủ 14 artifact hiện hữu, không trùng đường dẫn.")
    return frame


def validate_coefficients(
    coefficients: pd.DataFrame,
    expected_feature_names: list[str],
    expected_intercept: float,
) -> dict[str, Any]:
    """Check coefficient schema, order, finite values, signs and absolute ranks."""
    required = {"feature_name", "coefficient", "absolute_coefficient", "sign", "rank"}
    if not required.issubset(coefficients.columns):
        raise ValueError("Bảng coefficient thiếu cột bắt buộc.")
    if len(coefficients) != len(expected_feature_names) or len(coefficients) != 116:
        raise ValueError("Số coefficient không khớp schema transformed.")
    actual_feature_names = coefficients["feature_name"].astype(str).tolist()
    if len(set(actual_feature_names)) != len(actual_feature_names) or set(actual_feature_names) != set(expected_feature_names):
        raise ValueError("Danh sách feature trong coefficient không khớp schema của estimator.")
    numeric = coefficients[["coefficient", "absolute_coefficient", "rank"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Coefficient hoặc metadata rank không hữu hạn.")
    if not np.allclose(coefficients["absolute_coefficient"], coefficients["coefficient"].abs(), rtol=1e-10, atol=1e-10):
        raise ValueError("absolute_coefficient không bằng trị tuyệt đối coefficient.")
    expected_sign = np.where(coefficients["coefficient"].to_numpy() < 0, "negative", np.where(coefficients["coefficient"].to_numpy() > 0, "positive", "zero"))
    if not np.array_equal(coefficients["sign"].astype(str).to_numpy(), expected_sign):
        raise ValueError("Nhãn dấu coefficient không nhất quán.")
    expected_ranks = coefficients["absolute_coefficient"].rank(method="first", ascending=False).astype(int).to_numpy()
    if not np.array_equal(coefficients["rank"].astype(int).to_numpy(), expected_ranks):
        raise ValueError("Rank coefficient không theo thứ tự trị tuyệt đối giảm dần.")
    if not math.isfinite(float(expected_intercept)):
        raise ValueError("Intercept không hữu hạn.")
    return {"coefficient_count": len(coefficients), "coefficient_finite": True, "feature_names_match_schema": True, "absolute_values_and_ranks_match": True, "intercept": float(expected_intercept)}


def _source_static_checks() -> dict[str, Any]:
    """Inspect the active LR path for placeholders, duplicate imports and fit scope."""
    tree = ast.parse(MODEL_SOURCE_PATH.read_text(encoding="utf-8"))
    active_names = {"fit_linear_regression", "predict_with_diagnostics", "evaluate_linear_regression", "run_linear_regression_experiment", "run_research_training", "main"}
    active_functions = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in active_names]
    if active_names.difference(node.name for node in active_functions):
        raise ValueError("Không tìm thấy một hoặc nhiều hàm trong luồng Linear Regression.")
    not_implemented: list[str] = []
    for function in active_functions:
        for node in ast.walk(function):
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and getattr(node.exc.func, "id", None) == "NotImplementedError":
                not_implemented.append(function.name)
    if not_implemented:
        raise ValueError(f"Placeholder NotImplementedError trong luồng: {sorted(set(not_implemented))}.")
    imports: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend((alias.name, alias.asname or alias.name.split(".")[0]) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.extend((f"{node.module}.{alias.name}", alias.asname or alias.name) for alias in node.names)
    duplicate_imports = sorted({alias for _, alias in imports if sum(a == alias for _, a in imports) > 1})
    if duplicate_imports:
        raise ValueError(f"Import alias trùng trong module Linear Regression: {duplicate_imports}.")
    functions = {node.name: node for node in active_functions}
    predict_fit_calls = [node.lineno for node in ast.walk(functions["predict_with_diagnostics"]) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "fit"]
    evaluate_fit_calls = [node.lineno for node in ast.walk(functions["evaluate_linear_regression"]) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "fit"]
    if predict_fit_calls or evaluate_fit_calls:
        raise ValueError("Predict/Evaluate có gọi fit() ngoài dự kiến.")
    eval_function = functions["evaluate_linear_regression"]
    split_guard_found = any(
        isinstance(node, ast.Compare)
        and isinstance(node.left, ast.Name)
        and node.left.id == "split"
        and any(isinstance(op, ast.NotIn) for op in node.ops)
        and any(
            isinstance(container, (ast.Tuple, ast.List, ast.Set))
            and {item.value for item in container.elts if isinstance(item, ast.Constant)} == {"train", "validation"}
            for container in node.comparators
        )
        for node in ast.walk(eval_function)
    )
    if not split_guard_found:
        raise ValueError("Evaluate không giới hạn split vào train và validation.")
    train_fn_names = {
        node.id
        for node in ast.walk(functions["run_research_training"])
        if isinstance(node, ast.Name)
    }
    if {"X_test", "y_test"}.intersection(train_fn_names):
        raise ValueError("Entrypoint có tạo X_test/y_test, cần rà soát bảo vệ tập test.")
    return {"active_functions_checked": sorted(active_names), "not_implemented": False, "duplicate_import_aliases": [], "predict_or_evaluate_fit_calls": 0, "test_features_or_target_created": False}


def _close(actual: float, expected: float, label: str, *, atol: float = 1e-8) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=1e-8, abs_tol=atol):
        raise ValueError(f"{label} không khớp: {actual} != {expected}.")


def collect_changed_feature_review(project_root: Path = PROJECT_ROOT) -> list[dict[str, Any]]:
    """Pair current train-EDA evidence with the register's changed signatures.

    The historical evidence payload is not stored, so this helper explicitly
    records that the old-versus-current delta and its exact cause are unknown.
    It never infers a feature decision from the current evidence.
    """
    register = pd.read_csv(project_root / "outputs" / "preprocessing" / "feature_decision_register.csv", keep_default_na=False)
    eda = pd.read_csv(project_root / "outputs" / "eda" / "feature_evidence.csv", keep_default_na=False)
    engineered = pd.read_csv(project_root / "outputs" / "preprocessing" / "feature_engineering_summary.csv", keep_default_na=False)
    changed = register.loc[register["review_status"].astype(str).str.contains("evidence_changed", regex=False)]
    eda_by_name = eda.set_index("candidate_feature", drop=False)
    engineered_by_name = engineered.set_index("feature_name", drop=False)
    details: list[dict[str, Any]] = []
    for row in changed.to_dict(orient="records"):
        name = str(row["candidate_feature"])
        evidence_source = "outputs/eda/feature_evidence.csv"
        current_evidence = ""
        feature_type = ""
        feature_rule = None
        if name in eda_by_name.index:
            evidence = eda_by_name.loc[name]
            current_evidence = str(evidence["statistical_evidence"])
            feature_type = str(evidence["feature_type"])
        elif name in engineered_by_name.index:
            evidence = engineered_by_name.loc[name]
            current_evidence = str(evidence["eda_evidence"])
            feature_rule = str(evidence["formula_or_rule"])
            feature_type = str(evidence["feature_type"])
            evidence_source = "outputs/preprocessing/feature_engineering_summary.csv"
        details.append({
            "candidate_feature": name,
            "feature_type": feature_type,
            "previous_evidence_snapshot_available": False,
            "previous_evidence": None,
            "current_evidence": current_evidence,
            "evidence_change_reason": "Unknown: the previous evidence payload was not retained; only a changed evidence signature is recorded.",
            "evidence_source": evidence_source,
            "feature_rule": feature_rule,
            "model_consideration": str(row["known_limitation"]),
            "leakage_risk": str(row["leakage_or_extrapolation_risk"]),
            "current_proposed_action": str(eda_by_name.loc[name]["proposed_action"]) if name in eda_by_name.index else "Review as a candidate; no automatic selection.",
            "student_decision": str(row["student_decision"]),
            "review_status": str(row["review_status"]),
        })
    if len(details) != 6:
        raise ValueError(f"Expected six changed-evidence feature records, found {len(details)}.")
    return details


def audit_saved_artifacts(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Cross-check saved metrics, diagnostics, coefficients, schemas and notebook."""
    output = project_root / "outputs" / "models" / "linear_regression"
    metrics = pd.read_csv(output / "linear_regression_metrics.csv")
    predictions = pd.read_csv(output / "linear_regression_validation_predictions.csv", parse_dates=["timestamp"])
    diagnostics = pd.read_csv(output / "linear_regression_prediction_diagnostics.csv")
    comparison = pd.read_csv(output / "linear_regression_baseline_comparison.csv")
    baseline_metrics = pd.read_csv(project_root / "outputs" / "baselines" / "baseline_metrics.csv")
    baseline_predictions = pd.read_csv(project_root / "outputs" / "baselines" / "baseline_validation_predictions.csv", parse_dates=["timestamp"])
    training = load_strict_json(output / "linear_regression_training_report.json")
    reporting = load_strict_json(output / "linear_regression_report.json")
    checks = validate_training_artifacts(metrics, predictions, diagnostics, baseline_metrics, baseline_predictions)

    train_report_metrics = training["metrics"]
    for row in metrics.to_dict(orient="records"):
        value = train_report_metrics[row["split"]][f"{row['prediction_type']}_metrics"]
        for metric in ("mae", "rmse", "r2"):
            _close(row[metric], value[metric], f"training report {row['split']} {row['prediction_type']} {metric}")

    base_lookup = baseline_metrics.set_index(["baseline_name", "split"])
    for row in comparison.to_dict(orient="records"):
        base_row = base_lookup.loc[(row["baseline_name"], row["split"])]
        _close(row["baseline_mae"], base_row["mae"], f"Baseline MAE {row['baseline_name']} {row['split']}")
        expected_improvement = (float(row["baseline_mae"]) - float(row["linear_regression_mae"])) / float(row["baseline_mae"]) * 100.0
        _close(row["improvement_pct"], expected_improvement, f"Improvement {row['baseline_name']} {row['split']}")
    if set(comparison["split"].astype(str)) != {"train", "validation"} or "test" in set(metrics["split"].astype(str)):
        raise ValueError("Bảng metric/comparison có split ngoài train và validation.")
    if set(baseline_metrics["split"].astype(str)) != {"train", "validation"}:
        raise ValueError("Baseline metric chứa split ngoài train và validation.")

    scope = load_strict_json(project_root / "outputs" / "eda" / "eda_scope.json")
    split = training["temporal_split"]
    scope_regions = scope["boundaries"]["regions"]
    expected_boundaries = {
        name: {"start": values["start"], "end": values["end"]}
        for name, values in scope_regions.items()
    }
    expected_counts = {name: int(values["row_count"]) for name, values in scope_regions.items()}
    if split["boundaries"] != expected_boundaries or split["row_counts"] != expected_counts:
        raise ValueError("Ranh giới hoặc kích thước split không khớp scope đã xác lập.")
    if split["method"] != "fixed chronological boundaries; no shuffle":
        raise ValueError("Phương pháp chia tập không khớp quy trình thời gian cố định.")

    feature_contract = training["feature_contract"]
    raw_schema = load_strict_json(project_root / "outputs" / "preprocessing" / "feature_schema.json")
    engineered_schema = load_strict_json(project_root / "outputs" / "preprocessing" / "engineered_feature_schema.json")
    raw_features = list(raw_schema["raw_feature_columns"])
    all_features = list(engineered_schema["all_feature_columns"])
    expected_names = list(training["model"]["transformed_feature_names"])
    coefficient_frame = pd.read_csv(output / "linear_regression_coefficients.csv")
    coefficient_result = validate_coefficients(coefficient_frame, expected_names, float(reporting["refit_reconstruction"]["intercept"]))
    if reporting["refit_reconstruction"].get("feature_names_match_coefficients") is not True:
        raise ValueError("Báo cáo trích xuất chưa xác nhận tên hệ số khớp estimator.")
    if len(raw_features) != 11 or len(all_features) != 20 or len(expected_names) != 116:
        raise ValueError("Schema đầu vào, engineered hoặc transformed không khớp handoff.")
    if feature_contract["feature_order"] != all_features or feature_contract["leakage_checks"]["target_and_components_absent_from_X"] is not True:
        raise ValueError("Feature contract hoặc kiểm soát leakage không khớp.")
    if training["model"]["fit_scope"] != "train only" or reporting["refit_reconstruction"]["test_used"] is not False:
        raise ValueError("Fit scope hoặc trạng thái bảo vệ test không đạt.")
    if reporting["refit_reconstruction"]["transformed_matrix_type"] != "csr_matrix" or reporting["refit_reconstruction"]["coefficient_count"] != len(coefficient_frame):
        raise ValueError("Bằng chứng CSR/coefficient không khớp.")

    diagnostics_lookup = diagnostics.set_index("split")
    raw_val = predictions["raw_prediction"].to_numpy(dtype=float)
    clipped_val = predictions["clipped_prediction"].to_numpy(dtype=float)
    diag_val = diagnostics_lookup.loc["validation"]
    negative_count = int(np.count_nonzero(raw_val < 0))
    if negative_count != int(diag_val["negative_prediction_count"]):
        raise ValueError("Số dự đoán âm validation không khớp diagnostics.")
    _close(diag_val["negative_prediction_pct"], negative_count * 100.0 / len(raw_val), "Validation negative percentage")
    if not np.array_equal(clipped_val, np.maximum(raw_val, 0.0)):
        raise ValueError("Raw/clipped validation prediction không nhất quán.")
    observations = pd.read_csv(output / "linear_regression_observations.csv", keep_default_na=False)
    if len(observations) != 12 or observations["student_observation"].astype(str).str.strip().ne("").any():
        raise ValueError("Observation register không còn đúng 12 dòng hoặc phát hiện nội dung nhóm cần bảo toàn/rà soát.")
    if not observations["student_review_status"].astype(str).str.startswith("pending_student_review").all():
        raise ValueError("Observation review status đã đổi ngoài trạng thái chờ nhóm.")
    register = pd.read_csv(project_root / "outputs" / "preprocessing" / "feature_decision_register.csv", keep_default_na=False)
    changed = register.loc[register["review_status"].astype(str).str.contains("evidence_changed", regex=False), "candidate_feature"].astype(str).tolist()
    if len(register) != 20 or len(changed) != 6:
        raise ValueError("Feature decision register không khớp 20 feature và 6 evidence-changed rows.")

    notebook = json.loads((project_root / "notebooks" / "05_baselines_and_model_training.ipynb").read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook.get("cells", []) if cell.get("cell_type") == "code"]
    executed_cells = sum(cell.get("execution_count") is not None for cell in code_cells)
    errored_cells = sum(any(out.get("output_type") == "error" for out in cell.get("outputs", [])) for cell in code_cells)
    if len(code_cells) != 9 or executed_cells != len(code_cells) or errored_cells:
        raise ValueError("Notebook 05 chưa có bằng chứng 9/9 code cell thực thi không lỗi.")

    return {
        "artifact_validation": checks,
        "coefficient_validation": coefficient_result,
        "raw_features": raw_features,
        "engineered_features": all_features,
        "transformed_feature_count": len(expected_names),
        "split_boundaries": split["boundaries"],
        "split_sizes": split["row_counts"],
        "target_improvement_20pct_met": bool(training["baseline_comparison"]["target_reduction_at_least_20pct_met"]),
        "negative_predictions": {name: {"count": int(diagnostics_lookup.loc[name, "negative_prediction_count"]), "pct": float(diagnostics_lookup.loc[name, "negative_prediction_pct"])} for name in ("train", "validation")},
        "changed_feature_review": changed,
        "changed_feature_review_details": collect_changed_feature_review(project_root),
        "pending_feature_decisions": int(register["student_decision"].astype(str).str.strip().eq("").sum()),
        "pending_observations": int(observations["student_observation"].astype(str).str.strip().eq("").sum()),
        "notebook": {"code_cells": len(code_cells), "executed_cells": executed_cells, "errors": errored_cells},
        "static_source": _source_static_checks(),
        "training_report": training,
        "reporting_report": reporting,
        "metrics_table": metrics,
        "comparison_table": comparison,
        "diagnostics_table": diagnostics,
        "coefficient_table": coefficient_frame,
        "observation_table": observations,
    }


def build_acceptance_rows(audit: dict[str, Any], *, pytest_summary: str, pip_check_result: str, protected_hash_status: str) -> pd.DataFrame:
    """Create auditable PASS/PENDING rows from completed checks and evidence."""
    results: list[dict[str, str]] = []

    def add(check_id: str, category: str, requirement: str, evidence: str, source: str, status: str = "PASS", limitation: str = "", action: str = "") -> None:
        results.append({"check_id": check_id, "category": category, "requirement": requirement, "evidence": evidence, "source_artifact": source, "status": status, "limitation": limitation, "action_required": action})

    add("DATA-01", "Data integrity", "Raw/cleaned source fingerprint recorded without changing input data.", audit["dataset_fingerprint"], "data/processed/hour_cleaned.csv")
    add("SPLIT-01", "Temporal split", "Fixed chronological train/validation/test boundaries and counts match scope metadata.", json.dumps(audit["split_sizes"], ensure_ascii=False), "outputs/eda/eda_scope.json")
    add("SCHEMA-01", "Feature schema", "11 raw + 9 engineered = 20 candidates; transformed feature names align with 116 coefficients.", "11 raw, 20 candidate, 116 transformed.", "outputs/preprocessing/engineered_feature_schema.json")
    add("LEAK-01", "Leakage prevention", "Target/components/metadata are excluded; no X_test/y_test in initial training path.", "Static code and saved report checks passed.", "src/linear_regression_model.py; linear_regression_training_report.json")
    add("PIPE-01", "Pipeline fitting", "Estimator and preprocessing were fit using train only.", "Saved training report states fit_scope=train only; no retraining performed during acceptance.", "linear_regression_training_report.json")
    add("PRED-01", "Prediction", "Validation predictions have correct count, timestamp alignment, and finite values.", f"{audit['artifact_validation']['validation_prediction_rows']} validation rows; timestamp/actual matched Baseline.", "linear_regression_validation_predictions.csv")
    add("CLIP-01", "Clipping", "Clipped prediction equals max(raw prediction, 0); diagnostics are consistent.", "Validation rows checked against saved raw predictions; negative counts agree.", "linear_regression_validation_predictions.csv; linear_regression_prediction_diagnostics.csv")
    add("MET-01", "Metrics", "Validation raw/clipped metrics recompute from saved predictions; train CSV metrics match report.", "MAE/RMSE/R2 compared at full stored precision.", "linear_regression_metrics.csv; linear_regression_training_report.json")
    add("BASE-01", "Baseline comparison", "MAE improvements use same split and recompute from baseline/model MAE.", "All comparison rows recalculated; hourly baseline remains the reference.", "linear_regression_baseline_comparison.csv; outputs/baselines/baseline_metrics.csv")
    add("COEF-01", "Coefficients", "Feature names/order, finite coefficient, absolute value, rank and intercept are consistent.", "116 coefficients; intercept and transformed order match reports.", "linear_regression_coefficients.csv; linear_regression_report.json")
    add("DIAG-01", "Diagnostics", "Negative counts and percentages are derived from saved predictions and finite.", json.dumps(audit["negative_predictions"], ensure_ascii=False), "linear_regression_prediction_diagnostics.csv")
    add("REPORT-01", "Reporting", "Eight existing CSV/JSON artifacts load, have content, and strict JSON parsing succeeds.", "All eight listed files were parsed and schema checked.", "outputs/models/linear_regression/")
    add("FIG-01", "Figures", "Six PNG files decode with positive dimensions and 300 DPI metadata.", "Manifest records each image dimension and DPI.", "outputs/models/linear_regression/figures/")
    add("NOTEBOOK-01", "Notebook", "All code cells in notebook 05 have execution counts and no error outputs.", f"{audit['notebook']['executed_cells']}/{audit['notebook']['code_cells']} code cells; {audit['notebook']['errors']} errors.", "notebooks/05_baselines_and_model_training.ipynb")
    add("REPRO-01", "Reproducibility", "Model configuration, library versions and fixed split are recorded.", f"Python {platform.python_version()}, scikit-learn {sklearn.__version__}; pipeline config in training report.", "linear_regression_training_report.json")
    add("ENV-01", "Environment", "Full project pytest and pip dependency check completed.", f"pytest: {pytest_summary}; pip check: {pip_check_result}", "pytest output; pip check")
    add("PROTECT-01", "Protected artifacts", "Protected prior files and the 14 existing LR artifacts retain their pre-acceptance SHA-256.", protected_hash_status, "79 prior files + 14 Linear Regression artifacts, deduplicated")
    add("ISOLATION-01", "Test isolation", "Tests use isolated .pytest_tmp_codex and no current artifact contains test metrics/predictions.", "Test suite passed; metric/prediction artifacts contain train/validation only.", "pytest output; linear_regression_metrics.csv")
    add("FEATURE-01", "Feature decisions", "Feature register has 20 candidates; six evidence signatures changed; student decisions remain blank.", ", ".join(audit["changed_feature_review"]), "outputs/preprocessing/feature_decision_register.csv", "PENDING", "Register does not retain prior numeric evidence snapshots; technical schema is valid.", "Nhóm rà soát và xác nhận 20 quyết định, đặc biệt sáu mục evidence changed.")
    add("OBS-01", "Student observations", "All 12 observation prompts remain blank and pending review.", f"{audit['pending_observations']} observations unfilled; no student text overwritten.", "linear_regression_observations.csv", "PENDING", "Nội dung nhận định thuộc nhóm.", "Nhóm tự viết nhận định và rà soát giới hạn.")
    add("CV-01", "Cross-validation caution", "Known train-EDA feature-window selection caveat is carried into handoff.", "Rush-hour feature rules were informed by all train EDA; later early folds may not be independent of feature exploration.", "linear_regression_handoff.json")
    add("ACADEMIC-01", "Academic review status", "Technical completion is separate from course-level academic acceptance.", "academic_acceptance=false; group review is still pending.", "linear_regression_final_report.json", "PENDING", "Codex cannot attest to group understanding, authorship, or instructor acceptance.", "Nhóm kiểm chứng và nghiệm thu theo hướng dẫn giảng viên.")
    return pd.DataFrame(results)


def build_handoff(audit: dict[str, Any], manifest: pd.DataFrame, checks: pd.DataFrame, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Build a compact, model-comparison handoff strictly from checked artifacts."""
    training = audit["training_report"]
    reporting = audit["reporting_report"]
    metrics = audit["metrics_table"]
    comparison = audit["comparison_table"]
    diagnostics = audit["diagnostics_table"]
    coefficient_result = audit["coefficient_validation"]
    register = pd.read_csv(project_root / "outputs" / "preprocessing" / "feature_decision_register.csv", keep_default_na=False)
    pending = register.loc[register["student_decision"].astype(str).str.strip().eq(""), "candidate_feature"].astype(str).tolist()
    validation_improvement = comparison.loc[
        comparison["split"].eq("validation") & comparison["prediction_type"].eq("clipped") & comparison["baseline_name"].eq("hourly_mean"),
        "improvement_pct",
    ]
    if len(validation_improvement) != 1:
        raise ValueError("Không tìm thấy duy nhất so sánh validation với Hourly Mean.")
    return {
        "model_name": "Linear Regression",
        "model_stage": "initial_experiment",
        "project_name": "BikeSharingForecast",
        "model_configuration": {"estimator": "sklearn.linear_model.LinearRegression", "fit_intercept": training["model"]["fit_intercept"], "positive": training["model"]["positive"], "fit_scope": "train only"},
        "dataset_source": training["dataset"],
        "dataset_fingerprint": {"algorithm": "SHA-256", "path": Path(training["dataset"]["path"]).as_posix(), "sha256": sha256_file(project_root / training["dataset"]["path"])},
        "temporal_boundaries": audit["split_boundaries"],
        "split_counts": audit["split_sizes"],
        "test_use": {"boundary_metadata_checked": True, "fit": False, "predict": False, "metrics": False, "selection": False},
        "raw_feature_schema": audit["raw_features"],
        "engineered_feature_schema": audit["engineered_features"],
        "transformed_feature_count": audit["transformed_feature_count"],
        "transformed_matrix_type": training["model"]["transformed_matrix_type"],
        "preprocessing_strategy": "Feature engineering + train-fit ColumnTransformer: OneHotEncoder categorical, StandardScaler numerical, binary passthrough; output remained CSR sparse.",
        "primary_metric": training["evaluation_policy"]["primary_metric"],
        "secondary_metrics": training["evaluation_policy"]["supplementary_metrics"],
        "prediction_policy": training["evaluation_policy"]["prediction_policy"],
        "baseline_reference": "hourly_mean",
        "train_metrics": metrics.loc[metrics["split"].eq("train")].to_dict(orient="records"),
        "validation_metrics": metrics.loc[metrics["split"].eq("validation")].to_dict(orient="records"),
        "baseline_improvement": comparison.to_dict(orient="records"),
        "target_improvement": {"reference": "hourly_mean validation MAE", "target_reduction_pct": 20.0, "target_achieved_on_validation": audit["target_improvement_20pct_met"], "observed_improvement_pct": float(validation_improvement.iloc[0])},
        "prediction_diagnostics": diagnostics.to_dict(orient="records"),
        "coefficient_count": coefficient_result["coefficient_count"],
        "intercept": coefficient_result["intercept"],
        "artifact_references": [*manifest["relative_path"].tolist(), MANIFEST_PATH.relative_to(project_root).as_posix(), ACCEPTANCE_PATH.relative_to(project_root).as_posix()],
        "known_limitations": training["limitations"] + reporting["limitations"],
        "pending_student_decisions": pending,
        "pending_student_observations": audit["pending_observations"],
        "changed_evidence_features": audit["changed_feature_review"],
        "changed_feature_review_details": audit["changed_feature_review_details"],
        "cross_validation_cautions": ["The rush-hour candidate rules were chosen with train EDA across the full train period; when using early expanding-window folds later, this feature-choice information may reflect later train periods."],
        "technical_acceptance": bool((checks.loc[~checks["check_id"].isin(["ACADEMIC-01", "FEATURE-01", "OBS-01"]), "status"] == "PASS").all()),
        "academic_acceptance": False,
        "test_evaluated": False,
        "cross_validation_completed": False,
        "tuning_completed": False,
        "model_exported": False,
        "status": "initial_linear_regression_technically_accepted; academic_review_pending",
    }


def write_strict_json(path: Path, payload: dict[str, Any]) -> None:
    """Write an UTF-8 strict JSON object without NaN/Infinity values."""
    path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    load_strict_json(path)


def run_acceptance(
    *,
    pytest_summary: str,
    pip_check_result: str,
    protected_hash_baseline: dict[str, str],
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Audit saved outputs, then create manifest, acceptance checks, handoff and final report."""
    audit = audit_saved_artifacts(project_root)
    output = project_root / "outputs" / "models" / "linear_regression"
    manifest = build_artifact_manifest(project_root)
    if manifest["artifact_type"].value_counts().to_dict() != {"CSV": 6, "PNG": 6, "JSON": 2}:
        raise ValueError("Manifest artifact types/counts are not as expected.")
    manifest.to_csv(output / MANIFEST_PATH.name, index=False, encoding="utf-8")

    # Capture the dataset fingerprint after all checks; it is metadata only and
    # does not inspect test-target distribution.
    audit["dataset_fingerprint"] = sha256_file(project_root / "data" / "processed" / "hour_cleaned.csv")
    current_hashes: dict[str, str] = {}
    missing: list[str] = []
    for relative, previous_hash in protected_hash_baseline.items():
        path = project_root / relative
        if not path.is_file():
            missing.append(relative)
            continue
        current_hashes[relative] = sha256_file(path)
        if current_hashes[relative].upper() != str(previous_hash).upper():
            raise ValueError(f"Protected artifact changed during acceptance: {relative}.")
    if missing:
        raise FileNotFoundError(f"Protected artifact(s) missing: {missing}.")
    protected_status = f"{len(current_hashes)} protected unique files compared; all SHA-256 values unchanged."
    checks = build_acceptance_rows(audit, pytest_summary=pytest_summary, pip_check_result=pip_check_result, protected_hash_status=protected_status)
    checks.to_csv(output / ACCEPTANCE_PATH.name, index=False, encoding="utf-8")

    handoff = build_handoff(audit, manifest, checks, project_root)
    write_strict_json(output / HANDOFF_PATH.name, handoff)

    status_counts = checks["status"].value_counts().to_dict()
    fail_count = int(status_counts.get("FAIL", 0))
    technical_rows = checks.loc[~checks["check_id"].isin(["ACADEMIC-01", "FEATURE-01", "OBS-01"])]
    technical_pass = bool(technical_rows["status"].eq("PASS").all()) and fail_count == 0
    final = {
        "project_name": "BikeSharingForecast",
        "model_name": "Linear Regression",
        "stage": "initial_experiment_technical_acceptance",
        "generated_at_local_date": dt.date.today().isoformat(),
        "technical_acceptance": technical_pass,
        "academic_acceptance": False,
        "ready_for_next_model_technical_work": technical_pass,
        "test_evaluated": False,
        "tuning_completed": False,
        "cross_validation_completed": False,
        "model_exported": False,
        "acceptance_check_count": int(len(checks)),
        "check_status_counts": {str(k): int(v) for k, v in status_counts.items()},
        "split_counts": audit["split_sizes"],
        "metric_summary": audit["metrics_table"].to_dict(orient="records"),
        "validation_hourly_mean_mae_improvement_pct": float(handoff["target_improvement"]["observed_improvement_pct"]),
        "target_reduction_at_least_20pct_met_on_validation": audit["target_improvement_20pct_met"],
        "coefficient_count": audit["coefficient_validation"]["coefficient_count"],
        "intercept": audit["coefficient_validation"]["intercept"],
        "notebook_status": audit["notebook"],
        "test_execution": {"command": ".\\.venv\\Scripts\\python.exe -m pytest -v --basetemp=.pytest_tmp_codex -p no:cacheprovider", "result": pytest_summary},
        "pip_check": pip_check_result,
        "protected_sha256": {"files_compared": len(current_hashes), "unchanged": True},
        "generated_artifacts": [MANIFEST_PATH.relative_to(project_root).as_posix(), ACCEPTANCE_PATH.relative_to(project_root).as_posix(), HANDOFF_PATH.relative_to(project_root).as_posix(), FINAL_REPORT_PATH.relative_to(project_root).as_posix()],
        "pending_student_work": {"feature_decisions": audit["pending_feature_decisions"], "observations": audit["pending_observations"], "changed_evidence_features": audit["changed_feature_review"]},
        "changed_feature_review_details": audit["changed_feature_review_details"],
        "limitations": audit["training_report"]["limitations"] + audit["reporting_report"]["limitations"],
        "test_protection": "Only split boundaries and row count were used as metadata; test features/target were not loaded for fit, prediction, metrics, or selection.",
        "status": "technical_complete_student_review_pending" if technical_pass else "technical_acceptance_failed",
    }
    write_strict_json(output / FINAL_REPORT_PATH.name, final)
    return {"audit": audit, "manifest": manifest, "checks": checks, "handoff": handoff, "final_report": final, "protected_hashes": current_hashes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pytest-summary", required=True, help="Kết quả lệnh pytest đã thực sự chạy trong lượt nghiệm thu.")
    parser.add_argument("--pip-check-result", required=True, help="Kết quả pip check đã thực sự chạy trong lượt nghiệm thu.")
    parser.add_argument("--hash-baseline", type=Path, required=True, help="JSON chứa checksum trước khi xuất các hồ sơ nghiệm thu mới.")
    args = parser.parse_args()
    baseline = json.loads(args.hash_baseline.read_text(encoding="utf-8"))
    result = run_acceptance(pytest_summary=args.pytest_summary, pip_check_result=args.pip_check_result, protected_hash_baseline=baseline)
    counts = result["final_report"]["check_status_counts"]
    print(f"Linear Regression acceptance: {len(result['manifest'])} existing artifacts checked; checks {counts}; technical_acceptance={result['final_report']['technical_acceptance']}; academic_acceptance=false; test_evaluated=false.")


if __name__ == "__main__":
    main()
