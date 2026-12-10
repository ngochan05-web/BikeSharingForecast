"""Huấn luyện và đánh giá kỹ thuật Linear Regression cho Bước 6B.

Các hàm fit, predict và evaluate được dùng lại trong quy trình train/validation.
Entrypoint chỉ fit trên train, không dùng tập test và không tối ưu mô hình.
"""

from __future__ import annotations

import json
import platform
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.config import (
    BASELINE_METRICS_PATH,
    CLEANED_HOUR_DATA_PATH,
    EDA_SCOPE_PATH,
    ENGINEERED_FEATURE_SCHEMA_PATH,
    FEATURE_DECISION_REGISTER_PATH,
    FEATURE_EVIDENCE_PATH,
    FEATURE_ENGINEERING_REPORT_PATH,
    FEATURE_SCHEMA_PATH,
    MODELING_HANDOFF_PATH,
    PROJECT_ROOT,
)
from src.data_splitting import (
    FEATURE_ORDER,
    load_temporal_boundaries,
    split_data_by_time,
)
from src.eda import load_cleaned_data
from src.feature_engineering import ALL_FEATURE_COLUMNS, ENGINEERED_FEATURES
from src.metrics import (
    calculate_mae_improvement,
    calculate_regression_metrics,
    validate_regression_inputs,
)
from src.preprocessing_pipeline import create_linear_preprocessing_pipeline

FORBIDDEN_FEATURES = frozenset(
    {"cnt", "casual", "registered", "instant", "yr", "dteday", "timestamp"}
)
EvaluationSplit = Literal["train", "validation"]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models" / "linear_regression"
FIGURES_DIR = OUTPUT_DIR / "figures"
CLIPPING_POLICY = "clipped_primary_raw_secondary"
EXPECTED_SPLIT_ROWS = {"train": 10437, "validation": 3478, "test": 3464}
METRIC_PATH = OUTPUT_DIR / "linear_regression_metrics.csv"
BASELINE_COMPARISON_PATH = OUTPUT_DIR / "linear_regression_baseline_comparison.csv"
VALIDATION_PREDICTIONS_PATH = OUTPUT_DIR / "linear_regression_validation_predictions.csv"
DIAGNOSTICS_PATH = OUTPUT_DIR / "linear_regression_prediction_diagnostics.csv"
TRAINING_REPORT_PATH = OUTPUT_DIR / "linear_regression_training_report.json"


def build_linear_regression_pipeline() -> Pipeline:
    """Tạo Pipeline mới, chưa fit, nhận 11 cột gốc và gồm preprocessing + hồi quy.

    Mỗi lần gọi tạo estimator, encoder và scaler mới. Hàm không fit bất kỳ
    thành phần nào và không sử dụng dữ liệu.
    """
    preprocessing = create_linear_preprocessing_pipeline()
    estimator = LinearRegression(fit_intercept=True, positive=False)
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("regressor", estimator),
        ]
    )


def validate_model_inputs(
    X: pd.DataFrame,
    y: pd.Series | None = None,
) -> dict[str, Any]:
    """Kiểm tra schema X, leakage, kiểu số, giá trị hữu hạn và căn chỉnh y.

    ``X`` phải là DataFrame đúng thứ tự 11 đặc trưng gốc. Nếu truyền ``y``,
    nó phải là Series số, hữu hạn, không âm, cùng số dòng và cùng index với X.
    Hàm chỉ kiểm tra, không sửa hay sắp xếp lại đầu vào.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X phải là pandas DataFrame.")
    if X.empty:
        raise ValueError("X không được rỗng.")

    forbidden = sorted(FORBIDDEN_FEATURES.intersection(map(str, X.columns)))
    if forbidden:
        raise ValueError(f"X chứa cột bị cấm/leakage: {forbidden}.")

    actual = tuple(X.columns)
    expected = tuple(FEATURE_ORDER)
    missing = [column for column in expected if column not in X.columns]
    extra = [column for column in X.columns if column not in expected]
    if missing or extra or actual != expected:
        raise ValueError(
            "Schema X phải đúng 11 đặc trưng theo đúng thứ tự. "
            f"Thiếu={missing}; thừa={extra}; thứ tự thực tế={actual}."
        )
    if X.isna().to_numpy().any():
        raise ValueError("X chứa giá trị thiếu.")
    nonnumeric = [column for column in X if not pd.api.types.is_numeric_dtype(X[column])]
    if nonnumeric:
        raise TypeError(f"Các cột X phải có kiểu số; không hợp lệ: {nonnumeric}.")
    try:
        x_values = X.to_numpy(dtype=np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise TypeError("X phải chuyển được sang kiểu số hữu hạn.") from exc
    if not np.isfinite(x_values).all():
        raise ValueError("X chứa NaN hoặc Infinity.")

    summary: dict[str, Any] = {
        "row_count": int(len(X)),
        "feature_count": int(X.shape[1]),
        "feature_order": list(X.columns),
        "target_count": None,
        "index_aligned": None,
        "input_mutated": False,
    }
    if y is not None:
        if not isinstance(y, pd.Series):
            raise TypeError("y phải là pandas Series để kiểm tra index alignment.")
        if y.empty:
            raise ValueError("y không được rỗng.")
        if len(y) != len(X):
            raise ValueError(f"Số dòng X và y phải bằng nhau: {len(X)} != {len(y)}.")
        if not X.index.equals(y.index):
            raise ValueError("Index của X và y phải khớp nhau theo đúng thứ tự.")
        if not pd.api.types.is_numeric_dtype(y):
            raise TypeError("y phải có kiểu số.")
        try:
            y_values = y.to_numpy(dtype=np.float64, copy=False)
        except (TypeError, ValueError) as exc:
            raise TypeError("y phải chuyển được sang kiểu số hữu hạn.") from exc
        if not np.isfinite(y_values).all():
            raise ValueError("y chứa NaN hoặc Infinity.")
        if (y_values < 0).any():
            raise ValueError("y = cnt không được âm.")
        summary["target_count"] = int(len(y))
        summary["index_aligned"] = True
    return summary


def clip_nonnegative_predictions(raw_prediction: Any) -> np.ndarray:
    """Áp dụng chính sách thí nghiệm đã được nhóm xác nhận: max(prediction, 0).

    Trả mảng mới, không làm tròn và không thay đổi dữ liệu đầu vào.
    """
    try:
        values = np.asarray(raw_prediction, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("Dự đoán phải chuyển được sang mảng số.") from exc
    if values.ndim != 1:
        raise ValueError("Dự đoán phải là mảng một chiều.")
    if values.size == 0:
        raise ValueError("Dự đoán không được rỗng.")
    if not np.isfinite(values).all():
        raise ValueError("Dự đoán chứa NaN hoặc Infinity.")
    return np.maximum(values, 0.0)


def fit_linear_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    """Huấn luyện Pipeline Linear Regression trên tập train."""

    validate_model_inputs(X_train, y_train)

    pipeline = build_linear_regression_pipeline()

    pipeline.fit(X_train, y_train)

    return pipeline


def predict_with_diagnostics(
    pipeline: Pipeline,
    X: pd.DataFrame,
) -> dict[str, Any]:
    """Predict trên X đã hợp lệ và trả dự đoán cùng các chẩn đoán.

    Hàm chỉ gọi predict trên Pipeline đã fit; không fit lại hay làm tròn.
    clipped_prediction áp dụng chính sách max(raw, 0) đã được nhóm xác nhận
    làm kết quả chính của thí nghiệm Linear Regression ban đầu.
    """
    if not isinstance(pipeline, Pipeline):
        raise TypeError("pipeline phải là sklearn Pipeline.")
    validate_model_inputs(X)
    check_is_fitted(pipeline)

    try:
        raw_values = np.asarray(pipeline.predict(X), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("pipeline.predict(X) phải trả về các giá trị số.") from exc
    if raw_values.ndim != 1:
        raise ValueError("Prediction phải là mảng một chiều.")
    if raw_values.size != len(X):
        raise ValueError(
            f"Số prediction ({raw_values.size}) phải bằng số dòng X ({len(X)})."
        )
    if not np.isfinite(raw_values).all():
        raise ValueError("Prediction chứa NaN hoặc Infinity.")

    clipped_values = clip_nonnegative_predictions(raw_values)
    raw_prediction = pd.Series(
        raw_values.copy(), index=X.index, name="raw_prediction", dtype=np.float64
    )
    clipped_prediction = pd.Series(
        clipped_values.copy(), index=X.index, name="clipped_prediction", dtype=np.float64
    )

    negative_count = int(np.count_nonzero(raw_values < 0))
    diagnostics: dict[str, int | float] = {
        "n_samples": int(raw_values.size),
        "negative_prediction_count": negative_count,
        "negative_prediction_pct": float(negative_count * 100.0 / raw_values.size),
        "raw_prediction_min": float(raw_values.min()),
        "raw_prediction_max": float(raw_values.max()),
        "raw_prediction_mean": float(raw_values.mean()),
        "clipped_prediction_min": float(clipped_values.min()),
        "clipped_prediction_max": float(clipped_values.max()),
        "clipped_prediction_mean": float(clipped_values.mean()),
        "changed_prediction_count": int(np.count_nonzero(raw_values != clipped_values)),
    }
    return {
        "raw_prediction": raw_prediction,
        "clipped_prediction": clipped_prediction,
        "diagnostics": diagnostics,
    }


def evaluate_linear_regression(
    y_true: pd.Series,
    raw_prediction: pd.Series,
    clipped_prediction: pd.Series,
    *,
    split: EvaluationSplit,
) -> dict[str, Any]:
    """Tính metric raw và clipped trên train hoặc validation.

    Tái sử dụng validator và hàm metric trong src.metrics. Hai nhóm metric được
    trả riêng. Trong thí nghiệm ban đầu theo quyết định của nhóm, clipped là
    kết quả đánh giá chính; raw được giữ làm đối chiếu.
    """
    if split not in ("train", "validation"):
        raise ValueError("Phần 6B chỉ cho phép metric trên train hoặc validation.")
    if not all(
        isinstance(values, pd.Series)
        for values in (y_true, raw_prediction, clipped_prediction)
    ):
        raise TypeError("y_true và cả hai prediction phải là pandas Series.")
    if not (
        y_true.index.equals(raw_prediction.index)
        and y_true.index.equals(clipped_prediction.index)
    ):
        raise ValueError("Index của y_true, raw và clipped prediction phải khớp.")

    actual, raw_values = validate_regression_inputs(y_true, raw_prediction)
    clipped_actual, clipped_values = validate_regression_inputs(
        y_true, clipped_prediction
    )
    if (actual < 0).any():
        raise ValueError("Target y_true = cnt không được âm.")
    if (clipped_values < 0).any():
        raise ValueError("clipped_prediction không được âm.")
    expected_clipped = clip_nonnegative_predictions(raw_values)
    if not np.array_equal(clipped_values, expected_clipped):
        raise ValueError(
            "clipped_prediction phải nhất quán với max(raw_prediction, 0)."
        )

    return {
        "split": split,
        "n_samples": int(actual.size),
        "raw_metrics": calculate_regression_metrics(actual, raw_values),
        "clipped_metrics": calculate_regression_metrics(
            clipped_actual, clipped_values
        ),
        "clipping_policy_status": "group_confirmed_primary_for_initial_experiment",
    }


def validate_candidate_feature_contract() -> dict[str, Any]:
    """Kiểm tra schema ứng viên, leakage flags và modeling handoff trước khi fit."""
    required_paths = (
        FEATURE_SCHEMA_PATH,
        ENGINEERED_FEATURE_SCHEMA_PATH,
        FEATURE_DECISION_REGISTER_PATH,
        FEATURE_ENGINEERING_REPORT_PATH,
        MODELING_HANDOFF_PATH,
        FEATURE_EVIDENCE_PATH,
    )
    missing = [str(path.relative_to(PROJECT_ROOT)) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Thiếu artifact kiểm tra schema/leakage: {missing}.")

    raw_schema = json.loads(FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
    engineered_schema = json.loads(ENGINEERED_FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
    engineering_report = json.loads(FEATURE_ENGINEERING_REPORT_PATH.read_text(encoding="utf-8"))
    handoff = json.loads(MODELING_HANDOFF_PATH.read_text(encoding="utf-8"))
    register = pd.read_csv(FEATURE_DECISION_REGISTER_PATH, keep_default_na=False)
    evidence = pd.read_csv(FEATURE_EVIDENCE_PATH, keep_default_na=False)

    raw_features = tuple(raw_schema.get("raw_feature_columns", ()))
    feature_order = tuple(engineered_schema.get("all_feature_columns", ()))
    register_names = tuple(register.get("candidate_feature", pd.Series(dtype=str)).astype(str))
    if raw_features != tuple(FEATURE_ORDER):
        raise ValueError("11 đặc trưng gốc trong schema không khớp thứ tự đầu vào Pipeline.")
    if feature_order != tuple(ALL_FEATURE_COLUMNS) or len(feature_order) != 20:
        raise ValueError("Schema engineered phải giữ nguyên đúng 20 đặc trưng ứng viên đã xác nhận.")
    if register_names != feature_order or len(register) != 20:
        raise ValueError("Feature Decision Register không khớp đủ 20 đặc trưng theo schema.")
    if tuple(handoff.get("raw_feature_columns", ())) != raw_features:
        raise ValueError("Modeling handoff có danh sách đặc trưng gốc không nhất quán.")
    if tuple(handoff.get("engineered_feature_columns", ())) != tuple(ENGINEERED_FEATURES):
        raise ValueError("Modeling handoff có danh sách đặc trưng dẫn xuất không nhất quán.")
    if len(evidence) == 0 or "candidate_feature" not in evidence:
        raise ValueError("Bảng feature evidence rỗng hoặc sai schema.")

    leakage = engineering_report.get("leakage_checks", {})
    leakage_requirements = {
        "target_passed_to_feature_functions": False,
        "target_and_components_absent_from_X": True,
        "metadata_datetime_absent_from_X": True,
        "yr_used": False,
        "feature_generation_uses_future_or_target": False,
    }
    failed = {
        key: {"expected": value, "actual": leakage.get(key)}
        for key, value in leakage_requirements.items()
        if leakage.get(key) is not value
    }
    excluded = set(raw_schema.get("excluded_columns", ()))
    forbidden_in_features = sorted(set(feature_order).intersection(FORBIDDEN_FEATURES | excluded))
    if failed or forbidden_in_features:
        raise ValueError(
            "Kiểm tra leakage/schema không đạt; dừng trước khi fit. "
            f"leakage={failed}; forbidden={forbidden_in_features}."
        )

    if handoff.get("academic_review_status") != "pending_student_review":
        raise ValueError("Trạng thái academic review trong handoff không đúng kỳ vọng.")
    return {
        "raw_feature_count": len(raw_features),
        "engineered_feature_count": len(ENGINEERED_FEATURES),
        "total_feature_count": len(feature_order),
        "feature_order": list(feature_order),
        "feature_register_rows": int(len(register)),
        "feature_decisions_pending": int(register["student_decision"].astype(str).str.strip().eq("").sum()),
        "review_status_counts": {
            str(key): int(value)
            for key, value in register["review_status"].value_counts(dropna=False).items()
        },
        "leakage_checks": leakage_requirements,
        "schema_matches_handoff": True,
        "student_review_remains_pending": True,
    }


def collect_changed_feature_evidence_review() -> list[dict[str, Any]]:
    """Collect current train-EDA evidence for flagged features without altering group review fields."""
    register = pd.read_csv(FEATURE_DECISION_REGISTER_PATH, keep_default_na=False)
    evidence = pd.read_csv(FEATURE_EVIDENCE_PATH, keep_default_na=False)
    engineered = pd.read_csv(
        PROJECT_ROOT / "outputs" / "preprocessing" / "feature_engineering_summary.csv",
        keep_default_na=False,
    )
    evidence_by_feature = {
        str(row["candidate_feature"]): row for row in evidence.to_dict(orient="records")
    }
    engineered_by_feature = {
        str(row["feature_name"]): row for row in engineered.to_dict(orient="records")
    }
    review_notes = {
        "hr": "Known calendar value; can be redundant with cyclical time, day-period, and hour-workingday representations.",
        "weekday": "Known calendar value; overlaps information represented by weekend and workingday-derived fields.",
        "workingday": "Calendar flag; nonworking also includes holidays, so it is not synonymous with weekend.",
        "is_weekend": "Deterministic from weekday codes; overlaps calendar information but does not use current-row target.",
        "is_rush_hour": "Fixed clock-window hypothesis informed by train EDA; the transform uses only hr and workingday, though hypothesis selection is train-target-informed.",
        "day_period": "Fixed time bins informed by train hourly patterns; redundant with hr and cyclical representations is possible.",
    }
    rows = []
    flagged = register.loc[
        register["review_status"].astype(str).str.contains("evidence_changed", regex=False)
    ]
    for item in flagged.to_dict(orient="records"):
        name = str(item["candidate_feature"])
        evidence_row = evidence_by_feature.get(name, {})
        engineered_row = engineered_by_feature.get(name, {})
        current = str(
            evidence_row.get("statistical_evidence", "")
            or engineered_row.get("eda_evidence", "")
        )
        rows.append({
            "candidate_feature": name,
            "previous_evidence": "Prior numeric evidence snapshot is not retained in the current workspace; the register contains the current signature only.",
            "current_evidence": current,
            "change_reason": "The stored review status records an evidence-signature change; the source files do not preserve a prior evidence payload for exact delta reconstruction.",
            "technical_effect_and_limitation": review_notes.get(name, "Derived only from declared calendar/time fields; assess redundancy and transfer assumptions."),
            "target_leakage": "No direct target column is used by the feature transform; is_rush_hour rule selection was informed by train EDA and should be treated as a fixed, train-informed hypothesis.",
            "initial_experiment_action": "Retain only in the group's confirmed fixed 20-feature candidate schema for this initial experiment; this is not final feature selection.",
            "student_decision_preserved": str(item.get("student_decision", "")),
            "review_status_preserved": str(item.get("review_status", "")),
            "group_review_still_needed": True,
        })
    return rows


def run_linear_regression_experiment(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
) -> dict[str, Any]:
    """Fit train-only, rồi dự đoán/đánh giá train và validation, không nhận test."""
    validate_model_inputs(X_train, y_train)
    validate_model_inputs(X_validation, y_validation)
    X_train_before, y_train_before = X_train.copy(deep=True), y_train.copy(deep=True)
    X_validation_before, y_validation_before = X_validation.copy(deep=True), y_validation.copy(deep=True)
    pipeline = build_linear_regression_pipeline()
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted_pipeline = pipeline.fit(X_train, y_train)
    fit_seconds = float(time.perf_counter() - started)
    check_is_fitted(fitted_pipeline)

    train_prediction = predict_with_diagnostics(fitted_pipeline, X_train)
    validation_prediction = predict_with_diagnostics(fitted_pipeline, X_validation)
    train_metrics = evaluate_linear_regression(
        y_train,
        train_prediction["raw_prediction"],
        train_prediction["clipped_prediction"],
        split="train",
    )
    validation_metrics = evaluate_linear_regression(
        y_validation,
        validation_prediction["raw_prediction"],
        validation_prediction["clipped_prediction"],
        split="validation",
    )

    preprocessing = fitted_pipeline.named_steps["preprocessing"]
    transformed_train = preprocessing.transform(X_train)
    transformed_validation = preprocessing.transform(X_validation)
    if not sp.issparse(transformed_train) or not sp.issparse(transformed_validation):
        raise TypeError("Linear preprocessing dự kiến trả ma trận sparse; nhận được dense output.")
    if transformed_train.shape[1] != transformed_validation.shape[1]:
        raise ValueError("Số cột transformed train/validation không đồng nhất.")
    regressor = fitted_pipeline.named_steps["regressor"]
    if not np.isfinite(np.asarray(regressor.coef_, dtype=float)).all():
        raise ValueError("Hệ số Linear Regression chứa NaN hoặc Infinity.")
    if not X_train.equals(X_train_before) or not y_train.equals(y_train_before):
        raise RuntimeError("Quy trình đã làm thay đổi X_train hoặc y_train.")
    if not X_validation.equals(X_validation_before) or not y_validation.equals(y_validation_before):
        raise RuntimeError("Quy trình đã làm thay đổi X_validation hoặc y_validation.")

    return {
        "pipeline": fitted_pipeline,
        "fit_seconds": fit_seconds,
        "metrics": {"train": train_metrics, "validation": validation_metrics},
        "predictions": {"train": train_prediction, "validation": validation_prediction},
        "transformed_shapes": {
            "train": [int(value) for value in transformed_train.shape],
            "validation": [int(value) for value in transformed_validation.shape],
        },
        "transformed_matrix_type": type(transformed_train).__name__,
        "transformed_feature_names": [str(value) for value in preprocessing.get_feature_names_out()],
        "coefficient_count": int(np.asarray(regressor.coef_).size),
        "coefficient_finite": True,
        "fit_warnings": [str(item.message) for item in caught],
        "train_input_unchanged": X_train.equals(X_train_before) and y_train.equals(y_train_before),
        "validation_input_unchanged": X_validation.equals(X_validation_before) and y_validation.equals(y_validation_before),
    }


def build_metric_table(experiment: dict[str, Any]) -> pd.DataFrame:
    """Tạo bốn dòng metric raw/clipped lấy trực tiếp từ Evaluate."""
    rows = []
    for split_name in ("train", "validation"):
        for prediction_type, key in (("raw", "raw_metrics"), ("clipped", "clipped_metrics")):
            metrics = experiment["metrics"][split_name][key]
            rows.append({
                "split": split_name,
                "prediction_type": prediction_type,
                "n_samples": metrics["n_samples"],
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "r2": metrics["r2"],
                "r2_status": metrics["r2_status"],
                "primary_for_initial_experiment": prediction_type == "clipped",
            })
    return pd.DataFrame(rows)


def build_baseline_comparison(experiment: dict[str, Any], baseline_metrics: pd.DataFrame) -> pd.DataFrame:
    """So sánh raw/clipped MAE với 3 baseline trên cùng split/quan sát."""
    required = {"baseline_name", "split", "n_samples", "mae", "fit_scope", "evaluation_scope"}
    missing = sorted(required.difference(baseline_metrics.columns))
    if missing:
        raise ValueError(f"baseline_metrics.csv thiếu cột: {missing}.")
    rows = []
    baseline_names = ("global_mean", "hourly_mean", "hour_workingday_mean")
    for split_name in ("train", "validation"):
        for prediction_type, metric_key in (("raw", "raw_metrics"), ("clipped", "clipped_metrics")):
            model_mae = float(experiment["metrics"][split_name][metric_key]["mae"])
            model_n = int(experiment["metrics"][split_name][metric_key]["n_samples"])
            for baseline_name in baseline_names:
                match = baseline_metrics.loc[
                    baseline_metrics["baseline_name"].eq(baseline_name)
                    & baseline_metrics["split"].eq(split_name)
                ]
                if len(match) != 1:
                    raise ValueError(f"Cần đúng một dòng baseline {baseline_name}/{split_name}.")
                baseline = match.iloc[0]
                if str(baseline["fit_scope"]) != "train" or str(baseline["evaluation_scope"]) != split_name:
                    raise ValueError(f"Phạm vi fit/evaluation baseline không hợp lệ: {baseline_name}/{split_name}.")
                baseline_n = int(baseline["n_samples"])
                if baseline_n != model_n:
                    raise ValueError(f"Không so sánh MAE với số mẫu khác nhau: {baseline_name}/{split_name}.")
                improvement = calculate_mae_improvement(float(baseline["mae"]), model_mae)
                rows.append({
                    "split": split_name,
                    "prediction_type": prediction_type,
                    "primary_for_initial_experiment": prediction_type == "clipped",
                    "baseline_name": baseline_name,
                    "baseline_n_samples": baseline_n,
                    "model_n_samples": model_n,
                    "baseline_mae": float(baseline["mae"]),
                    "linear_regression_mae": model_mae,
                    "improvement_pct": improvement["improvement_pct"],
                    "improvement_status": improvement["status"],
                    "fit_scope": "train",
                })
    return pd.DataFrame(rows)


def build_validation_prediction_table(
    timestamp: pd.Series,
    actual: pd.Series,
    prediction: dict[str, Any],
) -> pd.DataFrame:
    """Ghép timestamp/actual/prediction đã căn index; residual dùng clipped chính thức."""
    raw = prediction["raw_prediction"]
    clipped = prediction["clipped_prediction"]
    if not timestamp.index.equals(actual.index) or not actual.index.equals(raw.index) or not raw.index.equals(clipped.index):
        raise ValueError("Timestamp, actual và predictions validation phải căn index.")
    residual = actual.astype(float) - clipped.astype(float)
    return pd.DataFrame({
        "timestamp": timestamp,
        "actual_cnt": actual,
        "raw_prediction": raw,
        "clipped_prediction": clipped,
        "residual": residual,
        "absolute_error": residual.abs(),
        "squared_error": residual.pow(2),
    }, index=actual.index)


def _json_safe(value: Any) -> Any:
    """Chuyển kiểu NumPy/Pandas sang JSON và giữ giá trị không xác định là null."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat(sep=" ")
    return value


def run_research_training() -> dict[str, Any]:
    """Tải train/validation theo scope cố định, fit trên train và xuất artifact 6B.2.4."""
    feature_contract = validate_candidate_feature_contract()
    boundaries = load_temporal_boundaries(EDA_SCOPE_PATH)
    cleaned = load_cleaned_data(CLEANED_HOUR_DATA_PATH)
    split_frames = split_data_by_time(cleaned, boundaries)
    actual_sizes = {name: int(len(frame)) for name, frame in split_frames.items()}
    if actual_sizes != EXPECTED_SPLIT_ROWS:
        raise ValueError(f"Kích thước temporal split khác scope dự kiến: {actual_sizes}.")

    train_frame = split_frames["train"]
    validation_frame = split_frames["validation"]
    # Không tạo X_test/y_test; tập test chỉ nằm trong kết quả kiểm tra ranh giới ở trên.
    X_train = train_frame.loc[:, list(FEATURE_ORDER)].copy(deep=True)
    y_train = train_frame.loc[:, "cnt"].copy(deep=True)
    X_validation = validation_frame.loc[:, list(FEATURE_ORDER)].copy(deep=True)
    y_validation = validation_frame.loc[:, "cnt"].copy(deep=True)
    train_X_before, train_y_before = X_train.copy(deep=True), y_train.copy(deep=True)
    validation_X_before, validation_y_before = X_validation.copy(deep=True), y_validation.copy(deep=True)

    experiment = run_linear_regression_experiment(X_train, y_train, X_validation, y_validation)
    if not X_train.equals(train_X_before) or not y_train.equals(train_y_before):
        raise RuntimeError("Fit/Predict đã làm thay đổi X_train hoặc y_train.")
    if not X_validation.equals(validation_X_before) or not y_validation.equals(validation_y_before):
        raise RuntimeError("Predict đã làm thay đổi X_validation hoặc y_validation.")

    baseline_metrics = pd.read_csv(BASELINE_METRICS_PATH)
    metric_table = build_metric_table(experiment)
    comparison = build_baseline_comparison(experiment, baseline_metrics)
    validation_predictions = build_validation_prediction_table(
        validation_frame["timestamp"], y_validation, experiment["predictions"]["validation"]
    )
    diagnostics = pd.DataFrame([
        {"split": split_name, **experiment["predictions"][split_name]["diagnostics"]}
        for split_name in ("train", "validation")
    ])
    if len(validation_predictions) != actual_sizes["validation"]:
        raise ValueError("Số dòng validation predictions không khớp validation split.")
    baseline_predictions = pd.read_csv(BASELINE_METRICS_PATH)
    if set(baseline_predictions["split"]) != {"train", "validation"}:
        raise ValueError("Artifact metric baseline chứa split ngoài train/validation.")
    val_comparison_predictions_path = PROJECT_ROOT / "outputs" / "baselines" / "baseline_validation_predictions.csv"
    baseline_prediction_rows = pd.read_csv(val_comparison_predictions_path, parse_dates=["timestamp"])
    if not validation_frame["timestamp"].reset_index(drop=True).equals(baseline_prediction_rows["timestamp"].reset_index(drop=True)):
        raise ValueError("Timestamp validation không khớp artifact baseline validation.")
    if not np.array_equal(y_validation.to_numpy(), baseline_prediction_rows["actual_cnt"].to_numpy()):
        raise ValueError("Actual validation không khớp artifact baseline; dừng để truy nguyên.")

    clipped_val_mae = float(experiment["metrics"]["validation"]["clipped_metrics"]["mae"])
    hourly_validation = comparison.loc[
        comparison["split"].eq("validation")
        & comparison["prediction_type"].eq("clipped")
        & comparison["baseline_name"].eq("hourly_mean")
    ].iloc[0]
    target_mae = float(hourly_validation["baseline_mae"]) * 0.8
    feature_names = experiment["transformed_feature_names"]
    if len(feature_names) != len(set(feature_names)):
        raise ValueError("Tên đặc trưng transformed bị trùng.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    metric_table.to_csv(METRIC_PATH, index=False, encoding="utf-8")
    comparison.to_csv(BASELINE_COMPARISON_PATH, index=False, encoding="utf-8")
    validation_predictions.reset_index(drop=True).to_csv(VALIDATION_PREDICTIONS_PATH, index=False, encoding="utf-8")
    diagnostics.to_csv(DIAGNOSTICS_PATH, index=False, encoding="utf-8")

    report = {
        "project": "BikeSharingForecast",
        "dataset": {"name": "UCI Bike Sharing hour.csv", "path": str(CLEANED_HOUR_DATA_PATH.relative_to(PROJECT_ROOT))},
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
        "temporal_split": {
            "boundary_source": str(EDA_SCOPE_PATH.relative_to(PROJECT_ROOT)),
            "method": "fixed chronological boundaries; no shuffle",
            "boundaries": {
                name: {"start": str(boundaries[name]["start_timestamp"]), "end": str(boundaries[name]["end_timestamp"])}
                for name in ("train", "validation", "test")
            },
            "row_counts": actual_sizes,
            "test_usage": "boundaries and row count verified only; no X_test/y_test, fit, predict, or metric",
        },
        "target": {"column": "cnt", "unit": "bike rentals per hour"},
        "feature_contract": feature_contract,
        "changed_feature_evidence_review": collect_changed_feature_evidence_review(),
        "model": {
            "estimator": "sklearn.linear_model.LinearRegression",
            "fit_intercept": True,
            "positive": False,
            "fit_scope": "train only",
            "fit_seconds": experiment["fit_seconds"],
            "transformed_matrix_type": experiment["transformed_matrix_type"],
            "transformed_shapes": experiment["transformed_shapes"],
            "transformed_feature_count": len(feature_names),
            "transformed_feature_names": feature_names,
            "coefficient_count": experiment["coefficient_count"],
            "coefficient_finite": experiment["coefficient_finite"],
            "fit_warnings": experiment["fit_warnings"],
        },
        "evaluation_policy": {
            "group_confirmed_before_fit": True,
            "prediction_policy": "clipped_prediction = max(0, raw_prediction)",
            "primary_prediction": "clipped",
            "primary_metric": "MAE",
            "supplementary_metrics": ["RMSE", "R2"],
            "raw_predictions_and_metrics_retained": True,
            "rounding_before_metric": False,
            "policy_applies_to_following_models": True,
        },
        "metrics": experiment["metrics"],
        "prediction_diagnostics": {
            split_name: experiment["predictions"][split_name]["diagnostics"]
            for split_name in ("train", "validation")
        },
        "baseline_comparison": {
            "reference_baseline": "hourly_mean",
            "comparisons": comparison.to_dict(orient="records"),
            "validation_hourly_mean_target_mae_20pct": target_mae,
            "validation_clipped_mae": clipped_val_mae,
            "target_reduction_at_least_20pct_met": bool(clipped_val_mae <= target_mae),
        },
        "checks": {
            "feature_leakage_passed": True,
            "preprocessing_fit_scope": "train only",
            "validation_used_only_for_evaluation": True,
            "prediction_alignment": True,
            "prediction_finite": True,
            "validation_timestamp_and_actual_match_baseline_artifact": True,
            "input_frames_unchanged": True,
            "test_metrics_created": False,
            "hyperparameter_tuning_or_cross_validation": False,
        },
        "limitations": [
            "The 20-feature schema is the group's fixed initial candidate experiment, not a final feature-selection decision.",
            "Six feature-register items remain pending review because their evidence signature changed; prior evidence snapshots were not retained, so exact old-versus-new numeric deltas cannot be reconstructed.",
            "Some predictors are deterministically related; coefficient interpretation may be limited by redundancy/multicollinearity.",
            "Rush-hour hypotheses were informed by train EDA; this is not an independent discovery within each future CV fold.",
            "Historical weather observations are not future-known inputs in operation; operational use requires forecast/scenario weather.",
            "No test evaluation, cross-validation, hyperparameter tuning, or second model is included in this phase.",
        ],
        "generated_artifacts": [
            str(path.relative_to(PROJECT_ROOT))
            for path in (METRIC_PATH, BASELINE_COMPARISON_PATH, VALIDATION_PREDICTIONS_PATH, DIAGNOSTICS_PATH, TRAINING_REPORT_PATH)
        ],
        "technical_validation": {"module_run": "completed", "pytest": "pending_external_run", "pip_check": "pending_external_run"},
        "student_review": {
            "initial_20_feature_schema_confirmed_for_this_experiment": True,
            "feature_decision_register_statuses_overwritten": False,
            "academic_review_complete": False,
            "group_must_review_interpretation_and_explain_code": True,
        },
        "status": "technical_experiment_complete; academic_review_pending",
    }
    TRAINING_REPORT_PATH.write_text(
        json.dumps(_json_safe(report), ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"experiment": experiment, "metrics_table": metric_table, "baseline_comparison": comparison, "report": report}


def main() -> None:
    """Fit train-only, đánh giá train/validation và ghi báo cáo bước 6B.2.4."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    result = run_research_training()
    print("Bước 6B.2.4 hoàn tất: Linear Regression fit trên train; metric chỉ cho train/validation.")
    print("Chính sách nhóm xác nhận: clipped prediction là chính; MAE chính, RMSE/R² bổ sung.")
    print("\nMetrics:")
    print(result["metrics_table"].to_string(index=False))
    print("\nBaseline comparison (clipped validation):")
    print(result["baseline_comparison"].loc[
        result["baseline_comparison"]["split"].eq("validation")
        & result["baseline_comparison"]["prediction_type"].eq("clipped")
    ].to_string(index=False))
    print("\nArtifact directory:", OUTPUT_DIR.relative_to(PROJECT_ROOT))
    print("Test split was not used for fit, predict, or metrics.")


if __name__ == "__main__":
    main()
