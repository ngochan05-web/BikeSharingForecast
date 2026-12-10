"""Tổng hợp và kiểm tra kỹ thuật quy trình chuẩn bị dữ liệu (Bước 5E).

Module này chỉ xác thực schema, chia tập, biến đổi đặc trưng và tạo hồ sơ bàn giao.
Không nhận target vào Pipeline, không huấn luyện mô hình và không xuất ma trận đã biến đổi.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn
from PIL import Image

from src.config import (
    CLEANED_HOUR_DATA_PATH, EDA_OUTPUT_DIR, EDA_SCOPE_PATH,
    FEATURE_EVIDENCE_PATH, PREPROCESSING_OUTPUT_DIR,
    FEATURE_SCHEMA_PATH, SPLIT_SUMMARY_PATH, SPLIT_REPORT_PATH,
    FEATURE_ENGINEERING_SUMMARY_PATH, ENGINEERED_FEATURE_SCHEMA_PATH,
    FEATURE_ENGINEERING_REPORT_PATH, PEAK_WINDOW_EVIDENCE_PATH,
    ENCODING_SUMMARY_PATH, SCALING_SUMMARY_PATH,
    TRANSFORMED_FEATURE_NAMES_PATH, PREPROCESSING_REPORT_PATH,
    PREPROCESSING_PIPELINE_CONFIGURATION_PATH,
    PREPROCESSING_PIPELINE_OUTPUT_SUMMARY_PATH,
    PREPROCESSING_PIPELINE_FEATURE_NAMES_PATH,
    PREPROCESSING_PIPELINE_MEMORY_SUMMARY_PATH,
    PREPROCESSING_PIPELINE_REPORT_PATH, PREPROCESSING_FIGURES_DIR,
    PREPARATION_ARTIFACT_MANIFEST_PATH, FEATURE_DECISION_REGISTER_PATH,
    PREPARATION_VALIDATION_CHECKS_PATH, PREDICTION_INPUT_CONTRACT_PATH,
    MODELING_HANDOFF_PATH, PREPARATION_FINAL_REPORT_PATH,
    PROJECT_ROOT,
)
from src.data_splitting import (
    SPLIT_NAMES, load_temporal_boundaries, split_data_by_time,
    validate_data_splits, separate_features_target, build_split_summary,
)
from src.preprocessing_pipeline import (
    create_linear_preprocessing_pipeline, create_tree_preprocessing_pipeline,
    get_pipeline_feature_names, validate_pipeline_output,
)

REPORT_FILES = {
    "feature_schema": FEATURE_SCHEMA_PATH,
    "split_summary": SPLIT_SUMMARY_PATH,
    "split_report": SPLIT_REPORT_PATH,
    "feature_engineering_summary": FEATURE_ENGINEERING_SUMMARY_PATH,
    "engineered_feature_schema": ENGINEERED_FEATURE_SCHEMA_PATH,
    "feature_engineering_report": FEATURE_ENGINEERING_REPORT_PATH,
    "peak_window_evidence": PEAK_WINDOW_EVIDENCE_PATH,
    "encoding_summary": ENCODING_SUMMARY_PATH,
    "scaling_summary": SCALING_SUMMARY_PATH,
    "transformed_feature_names": TRANSFORMED_FEATURE_NAMES_PATH,
    "preprocessing_report": PREPROCESSING_REPORT_PATH,
    "pipeline_configuration": PREPROCESSING_PIPELINE_CONFIGURATION_PATH,
    "pipeline_output_summary": PREPROCESSING_PIPELINE_OUTPUT_SUMMARY_PATH,
    "pipeline_feature_names": PREPROCESSING_PIPELINE_FEATURE_NAMES_PATH,
    "pipeline_memory_summary": PREPROCESSING_PIPELINE_MEMORY_SUMMARY_PATH,
    "pipeline_report": PREPROCESSING_PIPELINE_REPORT_PATH,
}
FIGURE_NAMES = (
    "01_cyclical_encoding.png", "02_peak_hour_features.png",
    "03_scaling_before_after.png", "04_encoded_feature_counts.png",
    "05_preprocessing_pipeline_architecture.png", "06_pipeline_memory_comparison.png",
)
REGISTER_COLUMNS = (
    "candidate_feature", "feature_group", "source_columns", "evidence_reference",
    "availability_at_prediction_time", "leakage_or_extrapolation_risk",
    "known_limitation", "student_decision", "review_status", "evidence_signature",
)
CHECK_COLUMNS = (
    "check_id", "check_category", "check_description", "expected_condition",
    "actual_result", "evidence_reference", "status", "limitation",
)
FORBIDDEN_FEATURES = ("cnt", "casual", "registered", "instant", "yr", "dteday", "timestamp")


def _relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):  # naive timestamps are serialized as ISO text
        return value.isoformat(sep=" ")
    if value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, Path):
        return _relative(value)
    return value


def _strict_json(path: Path) -> dict[str, Any]:
    def reject(token: str) -> None:
        raise ValueError(f"JSON không hợp lệ: hằng số {token} không được phép.")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Bảng đầu vào thiếu hoặc rỗng: {_relative(path)}")
    return pd.read_csv(path)


def _blank_missing(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert missing cells to empty strings without pandas dtype warnings."""
    return frame.astype(object).where(pd.notna(frame), "")


def _load_report(name: str) -> dict[str, Any]:
    payload = _strict_json(REPORT_FILES[name])
    if not isinstance(payload, dict):
        raise ValueError(f"{name} phải chứa object JSON.")
    return payload


def validate_preparation_artifacts() -> pd.DataFrame:
    """Kiểm kê 16 báo cáo A–D và 6 ảnh: đọc được, schema có cột, ảnh PNG hợp lệ."""
    records: list[dict[str, Any]] = []
    for name, path in REPORT_FILES.items():
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Thiếu hoặc rỗng artifact {name}: {_relative(path)}")
        suffix = path.suffix.lower()
        schema: list[str] | str
        if suffix == ".csv":
            frame = pd.read_csv(path)
            if frame.empty and len(frame.columns) == 0:
                raise ValueError(f"CSV không có schema: {_relative(path)}")
            numeric = frame.select_dtypes(include=[np.number]).to_numpy(dtype=float)
            if numeric.size and np.isinf(numeric).any():
                raise ValueError(f"CSV chứa Infinity: {_relative(path)}")
            schema = list(frame.columns)
            rows = len(frame)
        elif suffix == ".json":
            payload = _strict_json(path)
            if not isinstance(payload, dict):
                raise ValueError(f"JSON gốc không phải object: {_relative(path)}")
            schema = list(payload)
            rows = None
        else:
            raise ValueError(f"Định dạng báo cáo không hỗ trợ: {path}")
        records.append({"artifact_type": "report", "artifact_name": name,
                        "path": _relative(path), "size_bytes": path.stat().st_size,
                        "sha256": _sha256(path), "rows": rows,
                        "schema": json.dumps(schema, ensure_ascii=False),
                        "technical_status": "passed"})

    for filename in FIGURE_NAMES:
        path = PREPROCESSING_FIGURES_DIR / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Thiếu hoặc rỗng hình: {_relative(path)}")
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
            dpi = image.info.get("dpi")
            if width <= 0 or height <= 0:
                raise ValueError(f"Kích thước PNG không hợp lệ: {_relative(path)}")
        records.append({"artifact_type": "figure", "artifact_name": filename.removesuffix(".png"),
                        "path": _relative(path), "size_bytes": path.stat().st_size,
                        "sha256": _sha256(path), "rows": None,
                        "schema": json.dumps({"width": width, "height": height, "dpi": dpi}, ensure_ascii=False),
                        "technical_status": "passed"})
    return pd.DataFrame(records)


def validate_feature_schema_consistency(raw_schema: Mapping[str, Any], engineered: Mapping[str, Any]) -> dict[str, Any]:
    """Đối chiếu allowlist, 11+9=20 cột, nhóm phân loại và cột bị cấm."""
    raw = list(raw_schema["raw_feature_columns"])
    derived = list(engineered["engineered_features"])
    all_features = list(engineered["all_feature_columns"])
    groups = [list(engineered[key]) for key in ("categorical_features", "binary_features", "numerical_features")]
    flat = [item for group in groups for item in group]
    if len(raw) != 11 or len(derived) != 9 or len(all_features) != 20:
        raise ValueError("Schema feature phải có 11 cột gốc, 9 dẫn xuất và 20 tổng.")
    if all_features != raw + derived:
        raise ValueError("Thứ tự schema tổng không khớp raw + engineered.")
    if len(flat) != len(set(flat)) or set(flat) != set(all_features):
        raise ValueError("Các nhóm categorical/binary/numerical bị giao nhau hoặc thiếu cột.")
    if set(FORBIDDEN_FEATURES).intersection(all_features):
        raise ValueError("Schema đầu vào chứa cột bị cấm/leakage/metadata.")
    if len(raw_schema["categorical_features"]) + len(raw_schema["binary_features"]) + len(raw_schema["numerical_features"]) != len(raw):
        raise ValueError("Các nhóm đặc trưng gốc không bao phủ allowlist.")
    return {"raw_feature_count": len(raw), "engineered_feature_count": len(derived),
            "total_feature_count": len(all_features), "group_sizes": [len(g) for g in groups],
            "groups_disjoint_and_complete": True, "forbidden_features_absent": True}


def validate_split_consistency(cleaned: pd.DataFrame, splits: Mapping[str, pd.DataFrame], boundaries: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Kiểm tra cấu trúc split và coverage, không thống kê target val/test."""
    if tuple(splits) != SPLIT_NAMES:
        raise ValueError(f"Cần đúng thứ tự split {SPLIT_NAMES}.")
    validate_data_splits(cleaned, dict(splits), dict(boundaries))
    summary = build_split_summary(dict(splits), dict(boundaries), len(cleaned))
    if int(summary["row_count"].sum()) != len(cleaned):
        raise ValueError("Tổng số hàng trong summary không bằng cleaned data.")
    if int(summary["missing_hours"].sum()) != int(summary["expected_hours"].sum() - summary["observed_hours"].sum()):
        raise ValueError("Số giờ thiếu không khớp lưới thời gian.")
    checks = {
        "source_rows": int(len(cleaned)), "split_rows": {k: int(len(v)) for k, v in splits.items()},
        "row_count_conserved": True,
        "chronological_order": all(splits[a]["timestamp"].max() < splits[b]["timestamp"].min() for a, b in zip(SPLIT_NAMES, SPLIT_NAMES[1:])),
        "timestamp_and_instant_disjoint": True,
        "reconstruction_matches": True,
        "coverage_by_split": summary[["split_name", "calendar_days", "expected_hours", "observed_hours", "missing_hours", "coverage_percentage"]].to_dict("records"),
    }
    return summary, checks


def _feature_evidence_index() -> dict[str, dict[str, Any]]:
    path = FEATURE_EVIDENCE_PATH
    if not path.is_file():
        return {}
    frame = _blank_missing(pd.read_csv(path))
    if "candidate_feature" not in frame:
        return {}
    return {str(row["candidate_feature"]): row for row in frame.to_dict("records")}


def build_feature_decision_register(previous: pd.DataFrame | None = None) -> pd.DataFrame:
    """Tạo đăng ký 20 ứng viên, giữ quyết định và trạng thái đã có theo khóa feature."""
    raw = _load_report("feature_schema")
    engineered = _load_report("engineered_feature_schema")
    summary = _blank_missing(_load_csv(FEATURE_ENGINEERING_SUMMARY_PATH))
    evidence = _feature_evidence_index()
    eng_by_name = {str(row["feature_name"]): row for row in summary.to_dict("records")}
    groups = {}
    for label, field in (("categorical", "categorical_features"), ("binary", "binary_features"), ("numerical", "numerical_features")):
        groups.update({name: label for name in engineered[field]})
    feature_names = list(engineered["all_feature_columns"])
    if len(feature_names) != 20:
        raise ValueError("Không tạo register nếu schema không có đúng 20 ứng viên.")
    calendar = set(raw["raw_feature_columns"]) - set(raw["numerical_features"])
    derived_sources = {
        "hour_sin": "hr", "hour_cos": "hr", "month_sin": "mnth", "month_cos": "mnth",
        "is_weekend": "weekday", "is_rush_hour": "hr, workingday",
        "is_nonworking_peak": "hr, workingday", "day_period": "hr",
        "hour_workingday": "hr, workingday",
    }
    rows = []
    old = {} if previous is None else {str(r["candidate_feature"]): r for r in previous.to_dict("records")}
    for name in feature_names:
        if name in derived_sources:
            source = derived_sources[name]
            ref = "outputs/preprocessing/feature_engineering_summary.csv"
            avail = "Derived from known calendar/time fields; depends on the declared deterministic rule."
            risk = "No target dependence; review fixed rule and whether its calendar assumptions transfer."
            limitation = "Candidate only; group decision remains pending."
        else:
            source = name
            ref = "outputs/eda/feature_evidence.csv; outputs/preprocessing/feature_schema.json"
            avail = ("Known from timestamp/calendar with a Washington D.C. calendar rule." if name in calendar
                     else "Requires weather forecast/scenario at prediction time; UCI contains historical observations.")
            risk = "No direct target leakage in the declared input schema."
            limitation = ("Season code mapping requires review." if name == "season" else
                          "Historical normalized weather is not future observed information." if name in raw["numerical_features"] or name == "weathersit" else
                          "Candidate only; group decision remains pending.")
        e = evidence.get(name, {})
        source_row = eng_by_name.get(name, {})
        stat = e.get("statistical_evidence", "") or e.get("rationale", "")
        if not stat and source_row:
            stat = f"Feature engineering rule recorded; train unique_count={source_row.get('train_unique_count', '')}; train missing={source_row.get('train_missing_count', '')}."
        signature = hashlib.sha256(f"{name}|{source}|{stat}|{avail}|{risk}|{limitation}".encode("utf-8")).hexdigest()
        prior = old.get(name, {})
        decision = str(prior.get("student_decision", e.get("student_decision", source_row.get("student_decision", ""))) or "")
        status = str(prior.get("review_status", e.get("review_status", source_row.get("review_status", "pending_student_review"))) or "pending_student_review")
        old_signature = str(prior.get("evidence_signature", "") or "")
        if old_signature and old_signature != signature:
            status = "pending_re_review"
        rows.append({"candidate_feature": name, "feature_group": groups[name], "source_columns": source,
                     "evidence_reference": ref, "availability_at_prediction_time": avail,
                     "leakage_or_extrapolation_risk": risk, "known_limitation": limitation,
                     "student_decision": decision, "review_status": status, "evidence_signature": signature})
    return pd.DataFrame(rows, columns=REGISTER_COLUMNS)


def build_prediction_input_contract(raw_schema: Mapping[str, Any], engineered: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "contract_version": "1.0",
        "source_dataset": "UCI Bike Sharing Dataset, hour.csv (historical Washington D.C. data)",
        "required_input_features": list(raw_schema["raw_feature_columns"]),
        "input_feature_types": {name: raw_schema["expected_dtypes"].get(name, "as specified by feature schema") for name in raw_schema["raw_feature_columns"]},
        "verified_domains": {"calendar_codes": "Use documented/empirically checked integer codes; season mapping remains under group review.",
                             "weather_numeric": "Retain normalized source values; physical-unit conversion is not asserted."},
        "calendar_consistency_rules": ["hour, weekday, month and date fields must agree with supplied prediction timestamp and Washington D.C. calendar conventions."],
        "weather_availability_requirements": "For future operational inputs, weather fields must come from forecasts or an explicit scenario available at prediction time; historical future observations are not known in advance.",
        "forbidden_columns": list(FORBIDDEN_FEATURES),
        "engineered_features": list(engineered["engineered_features"]),
        "unknown_category_policy": "The current encoder uses handle_unknown='ignore'; a valid unseen category produces all-zero encoded columns for that field and should be monitored.",
        "invalid_input_policy": "Reject values outside verified domains; do not silently clip or recode.",
        "missing_input_policy": "Reject missing required inputs; no imputer is configured in this preparation stage.",
        "output_target_definition": "cnt: total bicycle rentals across the system in one hour.",
        "forecast_horizon_definition": "Operational design target: 24 consecutive hourly predictions; this contract does not establish future forecast accuracy.",
        "limitations": ["Historical UCI weather is not a future weather forecast.", "Feature rules and season-code interpretation require student review."],
        "academic_review_status": "pending_student_review",
    }


def build_modeling_handoff(split_sizes: Mapping[str, int], feature_schema: Mapping[str, Any], engineered: Mapping[str, Any], pipeline_features: Mapping[str, list[str]], memory: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "project_name": "BikeSharingForecast", "dataset_path": _relative(CLEANED_HOUR_DATA_PATH),
        "temporal_boundary_source": _relative(EDA_SCOPE_PATH), "target_column": "cnt",
        "metadata_columns": list(feature_schema["metadata_columns"]),
        "raw_feature_columns": list(feature_schema["raw_feature_columns"]),
        "engineered_feature_columns": list(engineered["engineered_features"]),
        "split_sizes": dict(split_sizes),
        "available_pipeline_factories": ["src.preprocessing_pipeline.create_linear_preprocessing_pipeline()", "src.preprocessing_pipeline.create_tree_preprocessing_pipeline()"],
        "linear_preprocessing_strategy": "OneHotEncoder + StandardScaler for numerical + binary passthrough.",
        "tree_preprocessing_strategy": "OneHotEncoder + numerical and binary passthrough.",
        "required_fit_scope": "Pass X_train only to a fresh unfitted preprocessing Pipeline inside each temporal CV fold; transform validation/test only after fitting. Never pass y to preprocessing.",
        "expected_reference_output_shapes": {strategy: {split: shape for split, shape in values.items()} for strategy, values in pipeline_features.items()},
        "sparse_output_information": memory,
        "candidate_model_families": ["LinearRegression", "RandomForestRegressor", "GradientBoostingRegressor"],
        "candidate_baselines": ["Global Mean", "Hourly Mean", "Hour and Workingday Mean"],
        "candidate_feature_comparisons": ["11 original features", "20 candidate features", "keep both temp and atemp", "temp only", "atemp only", "review redundancy for linear models"],
        "temporal_validation_requirements": ["Use chronological validation such as TimeSeriesSplit.", "Fit preprocessing anew within every fold.", "EDA feature rules were proposed using the full train period and may inform earlier folds."],
        "test_set_usage_policy": "Do not use the test target to select features, models, or hyperparameters; reserve it for final evaluation.",
        "known_limitations": ["No model has been trained and no performance metric exists.", "Weather inputs require forecast/scenario data for operational use.", "Historical 2011–2012 data do not establish 2026–2028 forecast accuracy."],
        "technical_readiness": True, "academic_review_status": "pending_student_review",
        "remaining_student_tasks": ["Review and decide candidate features.", "Explain the schema, pipeline and leakage controls.", "Verify instructor requirements and complete academic interpretation."],
        "fitted_objects_included": False, "model_training_performed": False,
    }


def _run_pipeline_validation(splits: Mapping[str, pd.DataFrame], separated: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    shapes: dict[str, Any] = {}
    memory_rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    for strategy, factory in (("linear", create_linear_preprocessing_pipeline), ("tree", create_tree_preprocessing_pipeline)):
        pipeline = factory()
        if any(hasattr(step, "categories_") or hasattr(step, "mean_") for _, step in pipeline.steps):
            raise AssertionError(f"{strategy} factory returned fitted estimator.")
        x_train = separated["train"]["X"]
        pipeline.fit(x_train)
        feature_names = [str(n) for n in get_pipeline_feature_names(pipeline)]
        if len(feature_names) != len(set(feature_names)) or set(FORBIDDEN_FEATURES).intersection(feature_names):
            raise ValueError(f"Tên cột transformed của {strategy} bị trùng hoặc chứa cột cấm.")
        shapes[strategy] = {}
        details[strategy] = {"feature_count": len(feature_names), "feature_names": feature_names, "splits": {}}
        fitted_state = {}
        try:
            enc = pipeline.named_steps["column_transformer"].named_transformers_["categorical"]
            fitted_state["categories"] = [list(map(str, c)) for c in enc.categories_]
        except (KeyError, AttributeError):
            fitted_state["categories"] = []
        if strategy == "linear":
            scaler = pipeline.named_steps["column_transformer"].named_transformers_["numerical"]
            fitted_state["scaler_mean"] = scaler.mean_.copy()
            fitted_state["scaler_var"] = scaler.var_.copy()
        for split_name in SPLIT_NAMES:
            matrix = pipeline.transform(separated[split_name]["X"])
            check = validate_pipeline_output(pipeline, separated[split_name]["X"], matrix)
            shapes[strategy][split_name] = [int(x) for x in matrix.shape]
            details[strategy]["splits"][split_name] = {
                "shape": [int(x) for x in matrix.shape], "matrix_type": type(matrix).__name__,
                "dtype": str(matrix.dtype), "finite": bool(np.isfinite(matrix.data if sp.issparse(matrix) else matrix).all()),
                "row_count_preserved": check.get("row_count_preserved", True),
            }
            if sp.issparse(matrix):
                actual_bytes = int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)
                nnz_stored = int(matrix.nnz)
                nonzero_values = int(np.count_nonzero(matrix.data))
            else:
                actual_bytes = int(matrix.nbytes)
                nnz_stored = int(np.count_nonzero(matrix))
                nonzero_values = nnz_stored
            dense_bytes = int(matrix.shape[0] * matrix.shape[1] * matrix.dtype.itemsize)
            if split_name == "train":
                memory_rows.append({"strategy": strategy, "split_name": split_name,
                                    "matrix_type": type(matrix).__name__, "shape": [int(x) for x in matrix.shape],
                                    "dtype": str(matrix.dtype), "stored_entries": nnz_stored,
                                    "actual_nonzero_values": nonzero_values, "matrix_storage_bytes": actual_bytes,
                                    "dense_float64_estimate_bytes": dense_bytes,
                                    "storage_reduction_percentage": (1 - actual_bytes / dense_bytes) * 100 if dense_bytes else None,
                                    "storage_formula": "CSR data.nbytes + indices.nbytes + indptr.nbytes" if sp.issparse(matrix) else "ndarray.nbytes"})
        after_categories = [list(map(str, c)) for c in pipeline.named_steps["column_transformer"].named_transformers_["categorical"].categories_]
        if fitted_state["categories"] != after_categories:
            raise AssertionError("Encoder state changed during transform.")
        if strategy == "linear":
            scaler_after = pipeline.named_steps["column_transformer"].named_transformers_["numerical"]
            if not np.array_equal(fitted_state["scaler_mean"], scaler_after.mean_) or not np.array_equal(fitted_state["scaler_var"], scaler_after.var_):
                raise AssertionError("Scaler state changed during transform.")
    return {"shapes": shapes, "details": details}, memory_rows


def build_validation_checks(split_checks: Mapping[str, Any], schema_checks: Mapping[str, Any], pipeline: Mapping[str, Any], manifest: pd.DataFrame) -> pd.DataFrame:
    checks = [
        ("splits_conserved", "temporal_split", "Tổng các split bằng số dòng cleaned", True, split_checks["row_count_conserved"], "outputs/preprocessing/split_summary.csv"),
        ("splits_chronological", "temporal_split", "Các khoảng thời gian đúng thứ tự, không chồng lấn", True, split_checks["chronological_order"], "outputs/eda/eda_scope.json"),
        ("reconstruction", "temporal_split", "Ghép lại các split tái tạo cleaned source", True, split_checks["reconstruction_matches"], "src/data_splitting.validate_data_splits"),
        ("feature_counts", "feature_schema", "11 raw + 9 derived = 20 candidates", "11/9/20", f"{schema_checks['raw_feature_count']}/{schema_checks['engineered_feature_count']}/{schema_checks['total_feature_count']}", "outputs/preprocessing/engineered_feature_schema.json"),
        ("feature_groups", "feature_schema", "Ba nhóm bao phủ đủ, không giao nhau", True, schema_checks["groups_disjoint_and_complete"], "outputs/preprocessing/engineered_feature_schema.json"),
        ("leakage_columns", "data_leakage", "Cột cấm không xuất hiện trong feature schema", True, schema_checks["forbidden_features_absent"], "outputs/preprocessing/feature_schema.json"),
        ("part_d_artifacts", "artifact_completeness", "16 báo cáo A-D và 6 PNG đọc được", 22, len(manifest), "outputs/preprocessing/preparation_artifact_manifest.csv"),
    ]
    for strategy, splits in pipeline["shapes"].items():
        for split_name, shape in splits.items():
            checks.append((f"{strategy}_{split_name}_transform", "pipeline", "Transform có shape đúng và giữ hàng", True, shape[0] > 0 and shape[1] == pipeline["details"][strategy]["feature_count"], f"{shape[0]}x{shape[1]}", "in-memory fresh pipeline"))
    rows = [{"check_id": item[0], "check_category": item[1], "check_description": item[2],
             "expected_condition": str(item[3]), "actual_result": str(item[4]),
             "evidence_reference": item[5], "status": "passed" if bool(item[4]) else "failed",
             "limitation": "Validation/test chỉ được transform để xác thực schema; không dùng target hoặc metric."}
            for item in checks]
    return pd.DataFrame(rows, columns=CHECK_COLUMNS)


def build_preparation_report(environment: Mapping[str, Any], split_summary: pd.DataFrame,
                             split_checks: Mapping[str, Any], schema_checks: Mapping[str, Any],
                             pipeline: Mapping[str, Any], memory: list[dict[str, Any]],
                             manifest: pd.DataFrame, checks: pd.DataFrame,
                             test_result: Mapping[str, Any] | None = None,
                             notebook_result: Mapping[str, Any] | None = None) -> dict[str, Any]:
    raw_schema = _load_report("feature_schema")
    eng_schema = _load_report("engineered_feature_schema")
    return _json_safe({
        "project": "BikeSharingForecast", "source_dataset": _relative(CLEANED_HOUR_DATA_PATH),
        "environment": dict(environment), "data_integrity": {"input_files_read_only": True, "source_shape": [int(split_summary.row_count.sum()), 18]},
        "temporal_split": {"boundary_source": _relative(EDA_SCOPE_PATH), "summary": split_summary.to_dict("records"), "checks": dict(split_checks)},
        "missing_hour_coverage": split_summary[["split_name", "expected_hours", "observed_hours", "missing_hours", "coverage_percentage"]].to_dict("records"),
        "raw_feature_schema": raw_schema, "engineered_feature_schema": eng_schema,
        "encoding_summary": _load_csv(ENCODING_SUMMARY_PATH).to_dict("records"),
        "scaling_summary": _load_csv(SCALING_SUMMARY_PATH).to_dict("records"),
        "linear_pipeline": {"factory": "create_linear_preprocessing_pipeline", "fit_scope": "train only", "actual_features": pipeline["details"]["linear"]["feature_count"]},
        "tree_pipeline": {"factory": "create_tree_preprocessing_pipeline", "fit_scope": "train only", "actual_features": pipeline["details"]["tree"]["feature_count"]},
        "pipeline_output_shapes": pipeline["shapes"], "pipeline_validation_details": pipeline["details"],
        "sparse_memory_summary": memory,
        "feature_availability": raw_schema.get("feature_availability", {}),
        "leakage_checks": {"forbidden_columns": list(FORBIDDEN_FEATURES), "excluded_from_feature_schema": True, "target_passed_to_preprocessing": False},
        "consistency_checks": {"feature_schema": dict(schema_checks), "checks_passed": int((checks.status == "passed").sum()), "checks_failed": int((checks.status == "failed").sum())},
        "artifact_manifest": manifest.to_dict("records"),
        "technical_validation": {"module_execution": "passed", "pytest": dict(test_result or {"status": "not_run"}), "notebook": dict(notebook_result or {"status": "not_run"}), "artifacts": "passed" if len(manifest) == 22 else "failed"},
        "academic_review": {"student_review_pending": True, "academic_review_complete": False,
                            "student_decisions_pending": int((_blank_missing(pd.read_csv(FEATURE_DECISION_REGISTER_PATH))["student_decision"] == "").sum()) if FEATURE_DECISION_REGISTER_PATH.is_file() else 20},
        "modeling_handoff": {"technical_ready": bool((checks.status == "passed").all()), "modeling_started": False},
        "limitations": ["Dữ liệu thuộc Washington D.C. giai đoạn 2011–2012; không chứng minh dự báo thực tế 2026–2028.", "Thời tiết lịch sử không phải dữ báo thời tiết tương lai.", "Nhu cầu toàn hệ thống không cho biết tồn kho từng trạm."],
        "status": {"technical_complete": bool((checks.status == "passed").all()), "student_review_pending": True,
                   "academic_review_complete": False, "modeling_ready_technical": bool((checks.status == "passed").all()), "modeling_started": False},
    })


def export_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(dict(payload)), ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def update_final_validation(test_result: Mapping[str, Any], notebook_result: Mapping[str, Any],
                            figure_review: Mapping[str, Any] | None = None,
                            checksum_result: Mapping[str, Any] | None = None,
                            pip_check_result: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Record only actual post-run pytest/notebook evidence in the new final report."""
    report = _strict_json(PREPARATION_FINAL_REPORT_PATH)
    report["technical_validation"]["pytest"] = _json_safe(dict(test_result))
    report["technical_validation"]["notebook"] = _json_safe(dict(notebook_result))
    if figure_review is not None:
        report["technical_validation"]["figure_review"] = _json_safe(dict(figure_review))
    if checksum_result is not None:
        report["technical_validation"]["protected_checksum_check"] = _json_safe(dict(checksum_result))
        report["data_integrity"]["protected_checksum_check"] = _json_safe(dict(checksum_result))
    if pip_check_result is not None:
        report["technical_validation"]["pip_check"] = _json_safe(dict(pip_check_result))
    tests_ok = test_result.get("status") == "passed"
    notebook_ok = notebook_result.get("status") == "passed"
    checksum_ok = checksum_result is None or checksum_result.get("status") == "passed"
    pip_ok = pip_check_result is None or pip_check_result.get("status") == "passed"
    checks_ok = report.get("consistency_checks", {}).get("checks_failed") == 0
    technical = bool(tests_ok and notebook_ok and checksum_ok and pip_ok and checks_ok and report.get("technical_validation", {}).get("module_execution") == "passed")
    report["status"].update({"technical_complete": technical, "student_review_pending": True,
                             "academic_review_complete": False, "modeling_ready_technical": technical,
                             "modeling_started": False})
    report["academic_review"].update({"student_review_pending": True, "academic_review_complete": False})
    export_json(PREPARATION_FINAL_REPORT_PATH, report)
    return report


def run_preparation_validation(test_result: Mapping[str, Any] | None = None,
                               notebook_result: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Chạy kiểm tra Phần E và chỉ tạo sáu đầu ra mới; không gọi lại A-D modules."""
    cleaned = pd.read_csv(CLEANED_HOUR_DATA_PATH, parse_dates=["dteday", "timestamp"])
    raw_schema = _load_report("feature_schema")
    engineered = _load_report("engineered_feature_schema")
    boundaries = load_temporal_boundaries(EDA_SCOPE_PATH)
    splits = split_data_by_time(cleaned, boundaries)
    split_summary, split_checks = validate_split_consistency(cleaned, splits, boundaries)
    schema_checks = validate_feature_schema_consistency(raw_schema, engineered)
    separated = separate_features_target(splits)
    if any(not separated[name]["X"].index.equals(separated[name]["y"].index) or not separated[name]["X"].index.equals(separated[name]["metadata"].index) for name in SPLIT_NAMES):
        raise ValueError("Index X/y/metadata không thẳng hàng.")
    if tuple(separated["train"]["X"].columns) != tuple(raw_schema["raw_feature_columns"]):
        raise ValueError("Allowlist X khác schema đã lưu.")
    pipeline_result, memory = _run_pipeline_validation(splits, separated)
    manifest = validate_preparation_artifacts()
    previous = pd.read_csv(FEATURE_DECISION_REGISTER_PATH, keep_default_na=False) if FEATURE_DECISION_REGISTER_PATH.is_file() else None
    register = build_feature_decision_register(previous)
    contract = build_prediction_input_contract(raw_schema, engineered)
    handoff = build_modeling_handoff({n: len(splits[n]) for n in SPLIT_NAMES}, raw_schema, engineered,
                                     pipeline_result["shapes"], memory)
    checks = build_validation_checks(split_checks, schema_checks, pipeline_result, manifest)
    PREPROCESSING_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(PREPARATION_ARTIFACT_MANIFEST_PATH, index=False, encoding="utf-8")
    register.to_csv(FEATURE_DECISION_REGISTER_PATH, index=False, encoding="utf-8")
    checks.to_csv(PREPARATION_VALIDATION_CHECKS_PATH, index=False, encoding="utf-8")
    export_json(PREDICTION_INPUT_CONTRACT_PATH, contract)
    export_json(MODELING_HANDOFF_PATH, handoff)
    report = build_preparation_report({"python_version": platform.python_version(), "scikit_learn_version": sklearn.__version__},
                                      split_summary, split_checks, schema_checks, pipeline_result,
                                      memory, manifest, checks, test_result, notebook_result)
    export_json(PREPARATION_FINAL_REPORT_PATH, report)
    return {"split_summary": split_summary, "schema_checks": schema_checks,
            "pipeline": pipeline_result, "memory": memory, "manifest": manifest,
            "feature_register": register, "checks": checks, "report": report}


def main() -> None:
    result = run_preparation_validation()
    print(f"Phạm vi chia đã kiểm tra: {sum(result['split_summary'].row_count)} dòng; "
          f"feature schema {result['schema_checks']['total_feature_count']} ứng viên.")
    print(f"Kiểm kê {len(result['manifest'])} artifact A-D; "
          f"{len(result['checks'])} kiểm tra, {int((result['checks'].status == 'passed').sum())} passed.")
    print("Đã tạo báo cáo Phần E; chưa huấn luyện mô hình. Rà soát học thuật vẫn chờ nhóm.")


if __name__ == "__main__":
    main()
