"""Run and report the initial Gradient Boosting train/validation experiment.

Importing this module has no data or model side effects. The explicit runner
fits once on train, predicts train/validation, and never constructs test X/y.
"""

from __future__ import annotations

import hashlib
import argparse
import json
import math
import tempfile
import time
import warnings
import platform
from pathlib import Path
from typing import Any, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn
from PIL import Image
from sklearn.utils.validation import check_is_fitted

from src.config import (
    BASELINE_METRICS_PATH,
    BASELINE_VALIDATION_PREDICTIONS_PATH,
    CLEANED_HOUR_DATA_PATH,
    EDA_SCOPE_PATH,
    ENGINEERED_FEATURE_SCHEMA_PATH,
    FEATURE_DECISION_REGISTER_PATH,
    FEATURE_SCHEMA_PATH,
    PROJECT_ROOT,
)
from src.data_splitting import FEATURE_ORDER, load_temporal_boundaries
from src.data_splitting import split_data_by_time, separate_features_target
from src.eda import load_cleaned_data
from src.gradient_boosting_model import (
    CRITERION_COMPATIBILITY_NOTE,
    DEFAULT_GRADIENT_BOOSTING_PARAMS,
    evaluate_gradient_boosting,
    fit_gradient_boosting,
    predict_gradient_boosting_with_diagnostics,
)
from src.linear_regression_model import (
    METRIC_PATH as LINEAR_METRICS_PATH,
    VALIDATION_PREDICTIONS_PATH as LINEAR_VALIDATION_PREDICTIONS_PATH,
)
from src.metrics import calculate_mae_improvement, calculate_regression_metrics
from src.random_forest_reporting import build_feature_importance_frames

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models" / "gradient_boosting"
EXPECTED_SPLIT_ROWS = {"train": 10437, "validation": 3478, "test": 3464}
METRICS_NAME = "gradient_boosting_metrics.csv"
BASELINE_COMPARISON_NAME = "gradient_boosting_baseline_comparison.csv"
MODEL_COMPARISON_NAME = "gradient_boosting_model_comparison.csv"
VALIDATION_PREDICTIONS_NAME = "gradient_boosting_validation_predictions.csv"
PREDICTION_DIAGNOSTICS_NAME = "gradient_boosting_prediction_diagnostics.csv"
TRAINING_DIAGNOSTICS_NAME = "gradient_boosting_training_diagnostics.csv"
GENERALIZATION_NAME = "gradient_boosting_generalization_diagnostics.csv"
TRAINING_REPORT_NAME = "gradient_boosting_training_report.json"
ARTIFACT_NAMES = (
    METRICS_NAME,
    BASELINE_COMPARISON_NAME,
    MODEL_COMPARISON_NAME,
    VALIDATION_PREDICTIONS_NAME,
    PREDICTION_DIAGNOSTICS_NAME,
    TRAINING_DIAGNOSTICS_NAME,
    GENERALIZATION_NAME,
    TRAINING_REPORT_NAME,
)
FEATURE_IMPORTANCES_NAME = "gradient_boosting_feature_importances.csv"
GROUPED_IMPORTANCES_NAME = "gradient_boosting_grouped_feature_importances.csv"
TREE_STATISTICS_NAME = "gradient_boosting_tree_statistics.csv"
TRAINING_LOSS_NAME = "gradient_boosting_training_loss.csv"
STAGED_METRICS_NAME = "gradient_boosting_staged_metrics.csv"
GENERALIZATION_COMPARISON_NAME = "gradient_boosting_generalization_comparison.csv"
OBSERVATIONS_NAME = "gradient_boosting_observations.csv"
REPORT_NAME = "gradient_boosting_report.json"
FIGURES_DIR = OUTPUT_DIR / "figures"
FIGURE_NAMES = tuple(f"{i:02d}_{name}.png" for i, name in enumerate((
    "validation_mae_comparison", "train_validation_metrics", "actual_vs_predicted",
    "validation_first_week_predictions", "top20_feature_importances",
    "grouped_feature_importances", "validation_residual_distribution",
    "training_loss", "staged_mae", "tree_complexity", "raw_vs_clipped_metrics",
), start=1))
REPORTING_ARTIFACT_NAMES = (
    FEATURE_IMPORTANCES_NAME, GROUPED_IMPORTANCES_NAME, TREE_STATISTICS_NAME,
    TRAINING_LOSS_NAME, STAGED_METRICS_NAME, GENERALIZATION_COMPARISON_NAME,
    OBSERVATIONS_NAME, REPORT_NAME,
)
BASELINE_LABELS = {
    "global_mean": "Global Mean",
    "hourly_mean": "Hourly Mean",
    "hour_workingday_mean": "Hour × Workingday Mean",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    """Convert numpy/pandas values to strict-JSON-safe Python values."""
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat(sep=" ")
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _metric_rows(evaluations: Mapping[str, dict[str, Any]]) -> pd.DataFrame:
    """Flatten train/validation raw and clipped results into four rows."""
    rows: list[dict[str, Any]] = []
    for split in ("train", "validation"):
        if split not in evaluations:
            raise ValueError(f"Thiếu evaluation cho split={split}.")
        evaluation = evaluations[split]
        for prediction_type in ("raw", "clipped"):
            metrics = evaluation[f"{prediction_type}_metrics"]
            rows.append(
                {
                    "split": split,
                    "prediction_type": prediction_type,
                    "n_samples": int(metrics["n_samples"]),
                    "mae": float(metrics["mae"]),
                    "rmse": float(metrics["rmse"]),
                    "r2": metrics["r2"],
                    "r2_status": metrics["r2_status"],
                    "primary_for_initial_experiment": prediction_type == "clipped",
                    "fit_scope": "train",
                    "evaluation_scope": split,
                }
            )
    return pd.DataFrame(rows)


def build_baseline_comparison(
    baseline_metrics: pd.DataFrame,
    candidate_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Compare clipped Gradient Boosting metrics with the three baselines."""
    if "test" in set(baseline_metrics["split"].astype(str)):
        raise ValueError("Baseline metrics có test; dừng để bảo vệ tập test.")
    rows: list[dict[str, Any]] = []
    for split in ("train", "validation"):
        candidate_rows = candidate_metrics.loc[
            (candidate_metrics["split"] == split)
            & (candidate_metrics["prediction_type"] == "clipped")
        ]
        if len(candidate_rows) != 1:
            raise ValueError(f"Cần một metric clipped Gradient Boosting cho {split}.")
        candidate = candidate_rows.iloc[0]
        for key, label in BASELINE_LABELS.items():
            reference_rows = baseline_metrics.loc[
                (baseline_metrics["split"] == split)
                & (baseline_metrics["baseline_name"] == key)
            ]
            if len(reference_rows) != 1:
                raise ValueError(f"Cần đúng một metric {key} cho {split}.")
            reference = reference_rows.iloc[0]
            improvement = calculate_mae_improvement(
                float(reference["mae"]), float(candidate["mae"])
            )
            rows.append(
                {
                    "split": split,
                    "reference_baseline": label,
                    "prediction_type": "clipped",
                    "n_samples": int(candidate["n_samples"]),
                    "reference_mae": float(reference["mae"]),
                    "candidate_mae": float(candidate["mae"]),
                    "mae_difference_candidate_minus_reference": float(candidate["mae"])
                    - float(reference["mae"]),
                    "improvement_pct": improvement["improvement_pct"],
                    "improvement_status": improvement["status"],
                    "reference_rmse": float(reference["rmse"]),
                    "candidate_rmse": float(candidate["rmse"]),
                    "rmse_difference_candidate_minus_reference": float(candidate["rmse"])
                    - float(reference["rmse"]),
                    "reference_r2": None if pd.isna(reference["r2"]) else float(reference["r2"]),
                    "candidate_r2": candidate["r2"],
                    "r2_difference_candidate_minus_reference": (
                        None
                        if pd.isna(reference["r2"]) or candidate["r2"] is None
                        else float(candidate["r2"]) - float(reference["r2"])
                    ),
                    "difference_convention": "candidate metric minus reference metric",
                }
            )
    return pd.DataFrame(rows)


def build_model_comparison(
    linear_metrics: pd.DataFrame,
    random_forest_metrics: pd.DataFrame,
    candidate_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Compare clipped metrics with saved LR/RF results on matching splits."""
    rows: list[dict[str, Any]] = []
    for split in ("train", "validation"):
        candidate_rows = candidate_metrics.loc[
            (candidate_metrics["split"] == split)
            & (candidate_metrics["prediction_type"] == "clipped")
        ]
        if len(candidate_rows) != 1:
            raise ValueError(f"Cần một metric candidate clipped cho {split}.")
        candidate = candidate_rows.iloc[0]
        for name, frame in (("Linear Regression", linear_metrics), ("Random Forest", random_forest_metrics)):
            if "test" in set(frame["split"].astype(str)):
                raise ValueError(f"{name} metrics có test; dừng để bảo vệ tập test.")
            reference_rows = frame.loc[
                (frame["split"] == split) & (frame["prediction_type"] == "clipped")
            ]
            if len(reference_rows) != 1:
                raise ValueError(f"Cần một metric clipped {name} cho {split}.")
            reference = reference_rows.iloc[0]
            improvement = calculate_mae_improvement(
                float(reference["mae"]), float(candidate["mae"])
            )
            rows.append(
                {
                    "split": split,
                    "reference_model": name,
                    "candidate_model": "Gradient Boosting",
                    "n_samples": int(candidate["n_samples"]),
                    "reference_mae": float(reference["mae"]),
                    "candidate_mae": float(candidate["mae"]),
                    "mae_difference_candidate_minus_reference": float(candidate["mae"])
                    - float(reference["mae"]),
                    "mae_improvement_pct": improvement["improvement_pct"],
                    "improvement_status": improvement["status"],
                    "reference_rmse": float(reference["rmse"]),
                    "candidate_rmse": float(candidate["rmse"]),
                    "rmse_difference_candidate_minus_reference": float(candidate["rmse"])
                    - float(reference["rmse"]),
                    "reference_r2": None if pd.isna(reference["r2"]) else float(reference["r2"]),
                    "candidate_r2": candidate["r2"],
                    "r2_difference_candidate_minus_reference": (
                        None
                        if pd.isna(reference["r2"]) or candidate["r2"] is None
                        else float(candidate["r2"]) - float(reference["r2"])
                    ),
                    "difference_convention": "candidate metric minus reference metric",
                }
            )
    return pd.DataFrame(rows)


def build_validation_prediction_table(
    validation: pd.DataFrame,
    candidate_predictions: dict[str, Any],
    baseline_predictions: pd.DataFrame,
    linear_predictions: pd.DataFrame,
    random_forest_predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Join validation predictions by timestamp and verify actual alignment."""
    if validation.empty:
        raise ValueError("Validation fixture/partition không được rỗng.")
    if not validation["timestamp"].is_unique:
        raise ValueError("Timestamp validation bị trùng.")
    raw_series = candidate_predictions.get("raw_prediction")
    clipped_series = candidate_predictions.get("clipped_prediction")
    if not isinstance(raw_series, pd.Series) or not isinstance(clipped_series, pd.Series):
        raise TypeError("Candidate raw/clipped predictions phải là pandas Series.")
    if not raw_series.index.equals(validation.index) or not clipped_series.index.equals(
        validation.index
    ):
        raise ValueError("Index prediction candidate phải khớp index validation.")
    if len(raw_series) != len(validation) or len(clipped_series) != len(validation):
        raise ValueError("Số prediction candidate phải khớp số dòng validation.")
    try:
        raw_values = raw_series.to_numpy(dtype=np.float64, copy=True)
        clipped_values = clipped_series.to_numpy(dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise TypeError("Prediction candidate phải là dữ liệu số.") from exc
    if not np.isfinite(raw_values).all() or not np.isfinite(clipped_values).all():
        raise ValueError("Prediction candidate chứa NaN hoặc Infinity.")
    table = validation.loc[:, ["timestamp", "cnt"]].rename(columns={"cnt": "actual"}).copy()
    table["raw_prediction"] = raw_values
    table["clipped_prediction"] = clipped_values
    sources = [
        ("baseline", baseline_predictions, "actual_cnt"),
        ("linear_regression", linear_predictions, "actual" if "actual" in linear_predictions else "actual_cnt"),
        ("random_forest", random_forest_predictions, "actual" if "actual" in random_forest_predictions else "actual_cnt"),
    ]
    columns = {
        "baseline": ["global_mean_prediction", "hourly_mean_prediction", "hour_workingday_prediction"],
        "linear_regression": ["clipped_prediction"],
        "random_forest": ["clipped_prediction"],
    }
    rename = {
        "global_mean_prediction": "global_mean_prediction",
        "hourly_mean_prediction": "hourly_mean_prediction",
        "hour_workingday_prediction": "hour_workingday_mean_prediction",
        "clipped_prediction": None,
    }
    for label, source, actual_name in sources:
        required = {"timestamp", actual_name, *columns[label]}
        if not required.issubset(source.columns):
            raise ValueError(f"Validation artifact {label} thiếu cột: {sorted(required - set(source.columns))}.")
        if len(source) != len(validation) or source["timestamp"].duplicated().any():
            raise ValueError(f"Validation artifact {label} có số dòng/timestamp sai.")
        joined = table.loc[:, ["timestamp"]].merge(
            source.loc[:, ["timestamp", actual_name, *columns[label]]],
            on="timestamp",
            how="left",
            validate="one_to_one",
            sort=False,
        )
        if joined[actual_name].isna().any() or not np.array_equal(
            joined[actual_name].to_numpy(), table["actual"].to_numpy()
        ):
            raise ValueError(f"Actual validation không khớp {label}.")
        for source_column in columns[label]:
            if label == "baseline":
                target_column = rename[source_column]
            elif label == "linear_regression":
                target_column = "linear_regression_prediction"
            else:
                target_column = "random_forest_prediction"
            table[target_column] = joined[source_column].to_numpy(copy=True)

    if not np.array_equal(
        table["clipped_prediction"].to_numpy(),
        np.maximum(0.0, table["raw_prediction"].to_numpy()),
    ):
        raise ValueError("Candidate clipped prediction không khớp max(0, raw_prediction).")
    table["residual"] = table["actual"] - table["clipped_prediction"]
    table["absolute_error"] = np.abs(table["residual"])
    table["squared_error"] = np.square(table["residual"])
    return table


def build_generalization_diagnostics(
    metrics: pd.DataFrame,
    reference_metrics: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compute descriptive train/validation gaps from clipped metrics."""
    rows: list[dict[str, Any]] = []
    models = {"Gradient Boosting": metrics, **dict(reference_metrics)}
    for model_name, frame in models.items():
        if "test" in set(frame["split"].astype(str)):
            raise ValueError(f"{model_name} metrics chứa test.")
        selected: dict[str, pd.Series] = {}
        for split in ("train", "validation"):
            match = frame.loc[
                (frame["split"] == split) & (frame["prediction_type"] == "clipped")
            ]
            if len(match) != 1:
                raise ValueError(f"{model_name} cần một metric clipped cho {split}.")
            selected[split] = match.iloc[0]
        train, validation = selected["train"], selected["validation"]
        train_mae = float(train["mae"])
        validation_mae = float(validation["mae"])
        rows.append(
            {
                "model_name": model_name,
                "train_mae": train_mae,
                "validation_mae": validation_mae,
                "mae_gap_validation_minus_train": validation_mae - train_mae,
                "validation_train_mae_ratio": validation_mae / train_mae if train_mae != 0 else None,
                "train_rmse": float(train["rmse"]),
                "validation_rmse": float(validation["rmse"]),
                "rmse_gap_validation_minus_train": float(validation["rmse"]) - float(train["rmse"]),
                "train_r2": train["r2"],
                "validation_r2": validation["r2"],
                "r2_gap_train_minus_validation": (
                    None
                    if train["r2"] is None or validation["r2"] is None
                    else float(train["r2"]) - float(validation["r2"])
                ),
                "interpretation": "descriptive gap; no threshold-based overfitting conclusion",
            }
        )
    return pd.DataFrame(rows)


def _load_validation_reference(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["timestamp"])


def _require_no_test_metrics(frame: pd.DataFrame, label: str) -> None:
    if "split" not in frame or "test" in set(frame["split"].astype(str)):
        raise ValueError(f"{label} thiếu split hoặc chứa metric test; dừng thí nghiệm.")


def run_gradient_boosting_experiment() -> dict[str, Any]:
    """Fit exactly once on train, evaluate train/validation, and export 7 CSV + JSON.

    The cleaned file is read for its timestamp boundaries, but only train and
    validation feature/target objects are materialized. Test is used only for
    timestamp boundary/count metadata; its target is never selected or summarized.
    Existing output directories are not overwritten.
    """
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Đã có output Gradient Boosting tại {OUTPUT_DIR.relative_to(PROJECT_ROOT)}; "
            "dừng để không ghi đè thí nghiệm trước."
        )

    required = (
        CLEANED_HOUR_DATA_PATH,
        EDA_SCOPE_PATH,
        FEATURE_SCHEMA_PATH,
        ENGINEERED_FEATURE_SCHEMA_PATH,
        FEATURE_DECISION_REGISTER_PATH,
        BASELINE_METRICS_PATH,
        BASELINE_VALIDATION_PREDICTIONS_PATH,
        LINEAR_METRICS_PATH,
        LINEAR_VALIDATION_PREDICTIONS_PATH,
        PROJECT_ROOT / "outputs/models/linear_regression/linear_regression_handoff.json",
        PROJECT_ROOT / "outputs/models/linear_regression/linear_regression_final_report.json",
        PROJECT_ROOT / "outputs/models/random_forest/random_forest_handoff.json",
        PROJECT_ROOT / "outputs/models/random_forest/random_forest_final_report.json",
        PROJECT_ROOT / "outputs/models/random_forest/random_forest_training_report.json",
        PROJECT_ROOT / "outputs/models/random_forest/random_forest_metrics.csv",
        PROJECT_ROOT / "outputs/models/random_forest/random_forest_validation_predictions.csv",
    )
    missing = [path.relative_to(PROJECT_ROOT).as_posix() for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Thiếu artifact tiền kiểm: {missing}")

    lr_handoff_path = PROJECT_ROOT / "outputs/models/linear_regression/linear_regression_handoff.json"
    lr_final_path = PROJECT_ROOT / "outputs/models/linear_regression/linear_regression_final_report.json"
    rf_handoff_path = PROJECT_ROOT / "outputs/models/random_forest/random_forest_handoff.json"
    rf_final_path = PROJECT_ROOT / "outputs/models/random_forest/random_forest_final_report.json"
    rf_training_path = PROJECT_ROOT / "outputs/models/random_forest/random_forest_training_report.json"
    lr_handoff = json.loads(lr_handoff_path.read_text(encoding="utf-8"))
    lr_final = json.loads(lr_final_path.read_text(encoding="utf-8"))
    rf_handoff = json.loads(rf_handoff_path.read_text(encoding="utf-8"))
    rf_final = json.loads(rf_final_path.read_text(encoding="utf-8"))
    rf_training = json.loads(rf_training_path.read_text(encoding="utf-8"))
    if lr_handoff.get("technical_acceptance") is not True or lr_final.get("technical_acceptance") is not True:
        raise ValueError("Linear Regression chưa có technical acceptance; không thể dùng làm đối chiếu.")
    if lr_handoff.get("test_evaluated") is not False or lr_final.get("test_evaluated") is not False:
        raise ValueError("Linear Regression handoff ghi nhận test đã đánh giá.")
    if rf_handoff.get("handoff_status") != "pending_historical_test_inventory":
        raise ValueError("Random Forest handoff thay đổi ngoài trạng thái đã tiền kiểm.")
    rf_final_academic_status = rf_final.get("academic_acceptance")
    if rf_final_academic_status is None:
        rf_final_academic_status = rf_final.get("acceptance_summary", {}).get(
            "academic_acceptance"
        )
    if (
        rf_handoff.get("academic_acceptance") is not False
        or rf_final_academic_status is not False
    ):
        raise ValueError("Không thể bảo toàn trạng thái học thuật Random Forest.")
    if rf_handoff.get("test_evaluated") is not False or rf_training.get("test_usage", {}).get("metrics") is True:
        raise ValueError("Artifact Random Forest không đảm bảo trạng thái test chưa đánh giá.")

    dataset_sha = _sha256(CLEANED_HOUR_DATA_PATH)
    for label, handoff in (("Linear Regression", lr_handoff), ("Random Forest", rf_handoff)):
        fingerprint = handoff.get("dataset_fingerprint", {}).get("sha256", "").lower()
        if not fingerprint or dataset_sha != fingerprint:
            raise ValueError(f"Fingerprint dataset không khớp handoff {label}.")

    raw_schema = json.loads(FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
    engineered_schema = json.loads(ENGINEERED_FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
    raw_features = list(FEATURE_ORDER)
    engineered_features = engineered_schema.get("all_feature_columns")
    if raw_schema.get("raw_feature_columns") != raw_features:
        raise ValueError("Schema đầu vào không khớp thứ tự 11 đặc trưng.")
    if engineered_features != lr_handoff.get("engineered_feature_schema") or len(engineered_features or []) != 20:
        raise ValueError("Schema 20 đặc trưng không khớp Linear Regression handoff.")
    if rf_training.get("input_feature_columns") != raw_features:
        raise ValueError("Schema raw của Random Forest artifact không khớp.")
    rf_engineered_schema = list(rf_training.get("engineered_feature_columns", []))
    if rf_engineered_schema != engineered_features or len(rf_engineered_schema) != 20:
        raise ValueError("Schema 20 đặc trưng trong Random Forest artifact không khớp.")

    register = pd.read_csv(FEATURE_DECISION_REGISTER_PATH, keep_default_na=False)
    if len(register) != 20 or set(register["candidate_feature"]) != set(engineered_features):
        raise ValueError("Feature Decision Register không có đủ 20 đặc trưng.")
    evidence_changed = sorted(
        register.loc[
            register["review_status"].astype(str).str.contains("evidence_changed", case=False),
            "candidate_feature",
        ].astype(str).tolist()
    )
    expected_changed = {"hr", "weekday", "workingday", "is_weekend", "is_rush_hour", "day_period"}
    if set(evidence_changed) != expected_changed:
        raise ValueError("Các mục evidence changed khác với inventory đã tiền kiểm.")

    baseline_metrics = pd.read_csv(BASELINE_METRICS_PATH)
    linear_metrics = pd.read_csv(LINEAR_METRICS_PATH)
    random_forest_metrics = pd.read_csv(PROJECT_ROOT / "outputs/models/random_forest/random_forest_metrics.csv")
    for label, frame in (
        ("Baseline", baseline_metrics),
        ("Linear Regression", linear_metrics),
        ("Random Forest", random_forest_metrics),
    ):
        _require_no_test_metrics(frame, label)
    if set(baseline_metrics["split"].astype(str)) != {"train", "validation"}:
        raise ValueError("Baseline metrics phải chỉ gồm train và validation.")
    if set(linear_metrics["split"].astype(str)) != {"train", "validation"}:
        raise ValueError("Linear Regression metrics phải chỉ gồm train và validation.")
    if set(random_forest_metrics["split"].astype(str)) != {"train", "validation"}:
        raise ValueError("Random Forest metrics phải chỉ gồm train và validation.")

    boundaries = load_temporal_boundaries(EDA_SCOPE_PATH)
    cleaned = load_cleaned_data(CLEANED_HOUR_DATA_PATH)
    if len(cleaned) != sum(EXPECTED_SPLIT_ROWS.values()):
        raise ValueError("Tổng số hàng cleaned khác temporal split đã xác nhận.")
    if not pd.api.types.is_datetime64_any_dtype(cleaned["timestamp"]):
        raise TypeError("timestamp phải được parse thành datetime.")
    timestamp = cleaned["timestamp"]
    masks = {
        name: timestamp.between(boundaries[name]["start_timestamp"], boundaries[name]["end_timestamp"], inclusive="both")
        for name in ("train", "validation", "test")
    }
    counts = {name: int(mask.sum()) for name, mask in masks.items()}
    if counts != EXPECTED_SPLIT_ROWS:
        raise ValueError(f"Temporal split không khớp số hàng đã xác nhận: {counts}.")
    # Do not build test frame, X_test, y_test or test feature/target summaries.
    test_timestamps = timestamp.loc[masks["test"]]
    test_metadata = {
        "row_count": int(test_timestamps.size),
        "start_timestamp": test_timestamps.min(),
        "end_timestamp": test_timestamps.max(),
    }
    train = cleaned.loc[masks["train"]].copy(deep=True)
    validation = cleaned.loc[masks["validation"]].copy(deep=True)
    if not train["timestamp"].max() < validation["timestamp"].min() < test_metadata["start_timestamp"]:
        raise ValueError("Temporal order train/validation/test không hợp lệ.")

    X_train = train.loc[:, raw_features].copy(deep=True)
    y_train = train.loc[:, "cnt"].copy(deep=True).rename("cnt")
    X_validation = validation.loc[:, raw_features].copy(deep=True)
    y_validation = validation.loc[:, "cnt"].copy(deep=True).rename("cnt")
    train_before = (X_train.copy(deep=True), y_train.copy(deep=True))
    validation_before = (X_validation.copy(deep=True), y_validation.copy(deep=True))

    # One fresh estimator/pipeline and one fit call, on train only.
    fit_started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        fitted = fit_gradient_boosting(X_train, y_train)
    fit_seconds = float(time.perf_counter() - fit_started)
    check_is_fitted(fitted)

    train_predict_started = time.perf_counter()
    train_output = predict_gradient_boosting_with_diagnostics(fitted, X_train)
    train_predict_seconds = float(time.perf_counter() - train_predict_started)
    validation_predict_started = time.perf_counter()
    validation_output = predict_gradient_boosting_with_diagnostics(fitted, X_validation)
    validation_predict_seconds = float(time.perf_counter() - validation_predict_started)
    evaluations = {
        "train": evaluate_gradient_boosting(
            y_train,
            train_output["raw_prediction"],
            train_output["clipped_prediction"],
            split="train",
        ),
        "validation": evaluate_gradient_boosting(
            y_validation,
            validation_output["raw_prediction"],
            validation_output["clipped_prediction"],
            split="validation",
        ),
    }
    metrics_table = _metric_rows(evaluations)

    preprocessing = fitted.named_steps["preprocessing"]
    transformed_train = preprocessing.transform(X_train)
    transformed_validation = preprocessing.transform(X_validation)
    if not sp.issparse(transformed_train) or not sp.issparse(transformed_validation):
        raise TypeError("Tree preprocessing phải giữ sparse representation.")
    if transformed_train.shape[1] != transformed_validation.shape[1]:
        raise ValueError("Số transformed features giữa train/validation không khớp.")
    feature_names = np.asarray(preprocessing.get_feature_names_out(), dtype=str)
    if len(feature_names) != transformed_train.shape[1] or len(set(feature_names)) != len(feature_names):
        raise ValueError("Tên transformed features không khớp ma trận hoặc bị trùng.")

    estimator = fitted.named_steps["regressor"]
    stages_fitted = int(estimator.n_estimators_)
    feature_importances = np.asarray(estimator.feature_importances_, dtype=np.float64)
    if feature_importances.shape != (transformed_train.shape[1],):
        raise ValueError("Feature importance không khớp số transformed features.")
    importance_sum = float(feature_importances.sum())
    if not np.isfinite(feature_importances).all() or (feature_importances < 0).any():
        raise ValueError("Feature importance chứa giá trị không hợp lệ.")
    if not np.isclose(importance_sum, 1.0, rtol=1e-8, atol=1e-10):
        raise ValueError(f"Tổng feature importance khác 1: {importance_sum}.")
    train_score = np.asarray(getattr(estimator, "train_score_", []), dtype=np.float64)
    if train_score.size and (train_score.size != stages_fitted or not np.isfinite(train_score).all()):
        raise ValueError("train_score_ không khớp boosting stages hoặc chứa giá trị không hữu hạn.")

    baseline_comparison = build_baseline_comparison(baseline_metrics, metrics_table)
    linear_comparison_path = _load_validation_reference(LINEAR_VALIDATION_PREDICTIONS_PATH)
    rf_prediction_path = PROJECT_ROOT / "outputs/models/random_forest/random_forest_validation_predictions.csv"
    random_forest_predictions = _load_validation_reference(rf_prediction_path)
    baseline_predictions = _load_validation_reference(BASELINE_VALIDATION_PREDICTIONS_PATH)
    validation_prediction_table = build_validation_prediction_table(
        validation,
        validation_output,
        baseline_predictions,
        linear_comparison_path,
        random_forest_predictions,
    )
    model_comparison = build_model_comparison(linear_metrics, random_forest_metrics, metrics_table)
    generalization = build_generalization_diagnostics(
        metrics_table,
        {"Linear Regression": linear_metrics, "Random Forest": random_forest_metrics},
    )
    diagnostics_table = pd.DataFrame(
        [
            {"split": split, **prediction["diagnostics"]}
            for split, prediction in (("train", train_output), ("validation", validation_output))
        ]
    )
    actual_configuration = estimator.get_params(deep=False)
    training_diagnostics = pd.DataFrame(
        [
            {
                "fit_time_seconds": fit_seconds,
                "train_predict_time_seconds": train_predict_seconds,
                "validation_predict_time_seconds": validation_predict_seconds,
                "fit_call_count": 1,
                "n_samples_train": len(X_train),
                "n_samples_validation": len(X_validation),
                "transformed_feature_count": int(transformed_train.shape[1]),
                "transformed_train_rows": int(transformed_train.shape[0]),
                "transformed_validation_rows": int(transformed_validation.shape[0]),
                "matrix_type_train": type(transformed_train).__name__,
                "matrix_type_validation": type(transformed_validation).__name__,
                "matrix_dtype_train": str(transformed_train.dtype),
                "matrix_dtype_validation": str(transformed_validation.dtype),
                "boosting_stages_fitted": stages_fitted,
                "estimators_shape": json.dumps(list(estimator.estimators_.shape)),
                "feature_importance_count": int(feature_importances.size),
                "feature_importance_sum": importance_sum,
                "feature_importance_finite": True,
                "train_score_count": int(train_score.size),
                "last_train_score_internal_loss": float(train_score[-1]) if train_score.size else None,
                "criterion_parameter_from_get_params": str(actual_configuration.get("criterion")),
                "criterion_note": CRITERION_COMPATIBILITY_NOTE,
                "estimator_configuration_json": json.dumps(_json_safe(actual_configuration), ensure_ascii=False, allow_nan=False),
                "fit_warning_count": len(caught_warnings),
                "fit_warnings": json.dumps(
                    [f"{item.category.__name__}: {item.message}" for item in caught_warnings],
                    ensure_ascii=False,
                ),
            }
        ]
    )

    hourly_reference = baseline_comparison.loc[
        (baseline_comparison["split"] == "validation")
        & (baseline_comparison["reference_baseline"] == BASELINE_LABELS["hourly_mean"])
    ].iloc[0]
    target_mae = float(hourly_reference["reference_mae"]) * 0.8
    gb_validation = metrics_table.loc[
        (metrics_table["split"] == "validation") & (metrics_table["prediction_type"] == "clipped")
    ].iloc[0]
    target_achieved = bool(float(gb_validation["mae"]) <= target_mae)

    artifact_paths = {name: (OUTPUT_DIR / name).relative_to(PROJECT_ROOT).as_posix() for name in ARTIFACT_NAMES}
    report: dict[str, Any] = {
        "project": "BikeSharingForecast",
        "model": "sklearn.ensemble.GradientBoostingRegressor",
        "experiment_stage": "initial_experiment",
        "environment": {"python": __import__("platform").python_version(), "scikit_learn": sklearn.__version__},
        "dataset": {
            "source": "UCI Bike Sharing hour.csv; cleaned project copy",
            "path": CLEANED_HOUR_DATA_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": dataset_sha,
            "row_count": int(len(cleaned)),
            "target": "cnt",
        },
        "temporal_split": {
            "source": EDA_SCOPE_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "train": {"row_count": len(X_train), "start": boundaries["train"]["start_timestamp"], "end": boundaries["train"]["end_timestamp"]},
            "validation": {"row_count": len(X_validation), "start": boundaries["validation"]["start_timestamp"], "end": boundaries["validation"]["end_timestamp"]},
            "test_metadata_only": test_metadata,
            "test_usage": {"features_materialized": False, "target_selected": False, "fit": False, "predict": False, "metrics": False, "selection": False},
            "shuffle": False,
        },
        "feature_schema": {
            "raw_features": raw_features,
            "candidate_features": engineered_features,
            "candidate_feature_count": len(engineered_features),
            "transformed_feature_names": feature_names.tolist(),
            "transformed_feature_count": int(transformed_train.shape[1]),
            "fit_scope_for_one_hot_categories": "train only",
            "evidence_changed_features_retained": evidence_changed,
            "group_confirmation_scope": "schema confirmed by group for this initial Gradient Boosting experiment only; not a final feature decision",
        },
        "model_configuration": {
            "explicit_parameters": DEFAULT_GRADIENT_BOOSTING_PARAMS,
            "estimator_get_params": actual_configuration,
            "criterion_parameter_behavior": CRITERION_COMPATIBILITY_NOTE,
            "early_stopping": False,
            "fit_scope": "train only",
        },
        "preprocessing": {
            "strategy": "existing tree preprocessing pipeline",
            "categorical": "OneHotEncoder(handle_unknown='ignore')",
            "numerical": "passthrough",
            "binary": "passthrough",
            "scaling": False,
            "train_matrix": {"type": type(transformed_train).__name__, "shape": list(transformed_train.shape), "dtype": str(transformed_train.dtype)},
            "validation_matrix": {"type": type(transformed_validation).__name__, "shape": list(transformed_validation.shape), "dtype": str(transformed_validation.dtype)},
        },
        "prediction_policy": {"raw_retained": True, "primary": "clipped", "formula": "max(0, raw_prediction)", "round_before_metrics": False},
        "metrics": {
            "primary": "MAE",
            "secondary": ["RMSE", "R2"],
            "train": evaluations["train"],
            "validation": evaluations["validation"],
        },
        "prediction_diagnostics": {"train": train_output["diagnostics"], "validation": validation_output["diagnostics"]},
        "training_diagnostics": {
            "fit_time_seconds": fit_seconds,
            "train_predict_time_seconds": train_predict_seconds,
            "validation_predict_time_seconds": validation_predict_seconds,
            "fit_call_count": 1,
            "boosting_stages_fitted": stages_fitted,
            "estimators_shape": list(estimator.estimators_.shape),
            "feature_importance": {"count": int(feature_importances.size), "sum": importance_sum, "all_finite": True, "all_nonnegative": True},
            "train_score_curve": {"count": int(train_score.size), "last_internal_training_loss": float(train_score[-1]) if train_score.size else None, "interpretation": "estimator training loss, not MAE/RMSE and not validation loss"},
            "fit_warnings": [f"{item.category.__name__}: {item.message}" for item in caught_warnings],
        },
        "baseline_comparison": baseline_comparison.to_dict(orient="records"),
        "model_comparison": model_comparison.to_dict(orient="records"),
        "generalization_diagnostics": generalization.to_dict(orient="records"),
        "target_improvement": {"reference": "Hourly Mean validation clipped MAE", "reduction_goal_pct": 20.0, "target_mae": target_mae, "achieved": target_achieved},
        "staged_diagnostics": {"generated": False, "reason": "Optional diagnostics; not required to execute/evaluate the fixed 100-stage estimator, and no stage was selected."},
        "comparison_caveat": {"random_forest_handoff_status": rf_handoff.get("handoff_status"), "random_forest_artifacts_used_for_initial_comparison": True, "random_forest_academic_acceptance": False},
        "data_integrity": {"dataset_fingerprint_matches_linear_handoff": True, "split_counts_match_scope": counts, "validation_timestamps_actual_match_baseline_linear_and_random_forest": True, "input_mutated": False},
        "artifacts": list(artifact_paths.values()),
        "known_limitations": [
            "Initial fixed-configuration experiment only; no test evaluation, CV, tuning, feature selection, or model selection.",
            "Random Forest artifacts are used for comparison although its handoff remains pending historical test inventory and academic review.",
            "Feature Decision Register still has six evidence-changed entries without historical numeric snapshots; group confirmation applies only to this initial experiment.",
            "Peak-hour rules were proposed from train-period EDA; temporal cross-validation later must record possible fold-level selection bias.",
            "Historical 2011–2012 observations do not establish future operational performance or transfer to another city.",
            "The recorded train_score_ is estimator loss, not an evaluation metric and not validation loss.",
        ],
        "student_review": {"schema_confirmation_for_initial_experiment": True, "feature_register_final_decisions_completed": False, "research_interpretations_completed_by_group": False},
        "test_evaluated": False,
        "tuning_completed": False,
        "cross_validation_completed": False,
        "feature_selection_completed": False,
        "model_exported": False,
        "academic_acceptance": False,
        "status": "initial research experiment completed on train/validation; academic review pending",
    }

    frames = {
        METRICS_NAME: metrics_table,
        BASELINE_COMPARISON_NAME: baseline_comparison,
        MODEL_COMPARISON_NAME: model_comparison,
        VALIDATION_PREDICTIONS_NAME: validation_prediction_table,
        PREDICTION_DIAGNOSTICS_NAME: diagnostics_table,
        TRAINING_DIAGNOSTICS_NAME: training_diagnostics,
        GENERALIZATION_NAME: generalization,
    }
    # Confirm caller inputs remained unchanged before any output is committed.
    if not X_train.equals(train_before[0]) or not y_train.equals(train_before[1]):
        raise RuntimeError("Fit/predict đã thay đổi X_train hoặc y_train.")
    if not X_validation.equals(validation_before[0]) or not y_validation.equals(validation_before[1]):
        raise RuntimeError("Predict đã thay đổi X_validation hoặc y_validation.")
    if len(validation_prediction_table) != EXPECTED_SPLIT_ROWS["validation"]:
        raise ValueError("Validation prediction artifact không có đúng 3.478 dòng.")
    if not np.isfinite(validation_prediction_table.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("Validation prediction CSV có số liệu NaN/Infinity.")
    if "test" in set(metrics_table["split"].astype(str)):
        raise ValueError("Bảng metrics chứa test ngoài phạm vi.")

    # Write to a sibling temporary folder, then publish the complete artifact set atomically.
    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".gradient_boosting_build_", dir=OUTPUT_DIR.parent) as temp_name:
        staging = Path(temp_name)
        for name, frame in frames.items():
            frame.to_csv(staging / name, index=False, encoding="utf-8", date_format="%Y-%m-%d %H:%M:%S")
        _write_json(staging / TRAINING_REPORT_NAME, report)
        # Read back and validate strict JSON before publishing.
        json.loads((staging / TRAINING_REPORT_NAME).read_text(encoding="utf-8"), parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
        if OUTPUT_DIR.exists():
            raise FileExistsError("Output đã được tạo đồng thời; giữ nguyên bản hiện có.")
        staging.rename(OUTPUT_DIR)

    return {
        "metrics": metrics_table,
        "baseline_comparison": baseline_comparison,
        "model_comparison": model_comparison,
        "generalization": generalization,
        "fit_time_seconds": fit_seconds,
        "transformed_feature_count": int(transformed_train.shape[1]),
        "stages_fitted": stages_fitted,
        "artifacts": list(artifact_paths.values()),
    }


def build_gradient_boosting_tree_statistics(estimator: Any) -> pd.DataFrame:
    """Return structural statistics for each fitted boosting stage's single tree."""
    estimators = np.asarray(estimator.estimators_, dtype=object)
    if estimators.ndim != 2 or estimators.shape[1] != 1:
        raise ValueError(f"Unexpected Gradient Boosting estimators_ shape: {estimators.shape}.")
    rows = []
    for stage_index, wrapped in enumerate(estimators[:, 0], start=1):
        tree = wrapped.tree_
        rows.append({
            "stage": stage_index,
            "tree_index_within_stage": 0,
            "max_depth": int(tree.max_depth),
            "node_count": int(tree.node_count),
            "leaf_count": int(tree.n_leaves),
        })
    result = pd.DataFrame(rows)
    if len(result) != int(estimator.n_estimators_) or result.empty:
        raise ValueError("Tree statistics do not match fitted boosting stages.")
    if (result[["max_depth", "node_count", "leaf_count"]] < 0).any().any():
        raise ValueError("Tree statistics contain negative values.")
    if (result.leaf_count > result.node_count).any():
        raise ValueError("A tree has more leaves than nodes.")
    return result


def build_staged_metric_table(
    estimator: Any,
    train_matrix: Any,
    y_train: pd.Series,
    validation_matrix: Any,
    y_validation: pd.Series,
) -> pd.DataFrame:
    """Describe every fixed boosting stage; this does not select a stage or refit."""
    rows: list[dict[str, Any]] = []
    for split, matrix, target in (
        ("train", train_matrix, y_train),
        ("validation", validation_matrix, y_validation),
    ):
        for stage, raw in enumerate(estimator.staged_predict(matrix), start=1):
            values = np.asarray(raw, dtype=np.float64)
            if values.ndim != 1 or len(values) != len(target) or not np.isfinite(values).all():
                raise ValueError(f"Invalid staged prediction at {split}, stage {stage}.")
            clipped = np.maximum(0.0, values)
            raw_metrics = calculate_regression_metrics(target, pd.Series(values, index=target.index))
            clipped_metrics = calculate_regression_metrics(target, pd.Series(clipped, index=target.index))
            rows.append({
                "stage": stage,
                "split": split,
                "n_samples": len(target),
                "raw_mae": float(raw_metrics["mae"]),
                "raw_rmse": float(raw_metrics["rmse"]),
                "raw_r2": _json_safe(raw_metrics.get("r2")),
                "clipped_mae": float(clipped_metrics["mae"]),
                "clipped_rmse": float(clipped_metrics["rmse"]),
                "clipped_r2": _json_safe(clipped_metrics.get("r2")),
                "negative_prediction_count": int((values < 0).sum()),
                "negative_prediction_pct": float((values < 0).mean() * 100.0),
            })
    result = pd.DataFrame(rows)
    if result.empty or set(result.split) != {"train", "validation"}:
        raise ValueError("Staged diagnostics did not include train and validation.")
    return result


def _gradient_boosting_observations(
    metrics: pd.DataFrame,
    baseline: pd.DataFrame,
    comparison: pd.DataFrame,
    generalization: pd.DataFrame,
    importances: pd.DataFrame,
    grouped: pd.DataFrame,
    trees: pd.DataFrame,
    validation_predictions: pd.DataFrame,
    staged: pd.DataFrame,
) -> pd.DataFrame:
    """Build verifiable evidence prompts; student interpretation remains blank."""
    val = metrics.query("split == 'validation' and prediction_type == 'clipped'").iloc[0]
    hourly = baseline.query("split == 'validation' and reference_baseline == 'Hourly Mean'").iloc[0]
    lr = comparison.query("split == 'validation' and reference_model == 'Linear Regression'").iloc[0]
    rf = comparison.query("split == 'validation' and reference_model == 'Random Forest'").iloc[0]
    diag = pd.read_csv(OUTPUT_DIR / PREDICTION_DIAGNOSTICS_NAME).set_index("split")
    tree_summary = trees.max_depth.agg(["min", "mean", "max"]).to_dict()
    topics = [
        ("gb01", "Validation MAE vs Global Mean", baseline.query("split == 'validation' and reference_baseline == 'Global Mean'").iloc[0]["improvement_pct"], "baseline_comparison.csv", "What does this same-split difference show, and what does it not establish?", "One temporal validation window; descriptive comparison."),
        ("gb02", "Validation MAE vs Hourly Mean", hourly.improvement_pct, "baseline_comparison.csv", "How should the improvement over the principal baseline be interpreted?", "The baseline uses historical training averages."),
        ("gb03", "Validation MAE vs Hour × Workingday", baseline.query("split == 'validation' and reference_baseline == 'Hour × Workingday Mean'").iloc[0]["improvement_pct"], "baseline_comparison.csv", "How does this comparison differ from the simpler hourly baseline?", "Same validation scope; no uncertainty interval."),
        ("gb04", "20% MAE reduction target", float((hourly.reference_mae - val.mae) / hourly.reference_mae * 100), "metrics.csv; baseline_comparison.csv", "Was the prespecified target met on validation?", "Target is a study goal, not evidence of broad deployment performance."),
        ("gb05", "Comparison with Linear Regression", lr.mae_improvement_pct, "model_comparison.csv", "What is the clipped validation MAE difference under the common split?", "Initial fixed configurations only."),
        ("gb06", "RMSE and large errors", float(val.rmse), "metrics.csv; validation_predictions.csv", "What can the MAE/RMSE relationship suggest about error magnitudes?", "Aggregate metrics do not identify causes of individual errors."),
        ("gb07", "Validation R²", float(val.r2), "metrics.csv", "How does R² complement MAE for this prediction task?", "R² is relative to validation target variance."),
        ("gb08", "Train-validation generalization gap", float(generalization.query("model_name == 'Gradient Boosting'").iloc[0].mae_gap_validation_minus_train), "generalization_comparison.csv", "What possible explanations should be considered for the observed gap?", "Do not infer overfitting from a single gap alone."),
        ("gb09", "Validation/train MAE ratio", float(generalization.query("model_name == 'Gradient Boosting'").iloc[0].validation_train_mae_ratio), "generalization_comparison.csv", "What does this ratio describe, and what additional evidence is needed?", "Descriptive ratio; no threshold-based conclusion."),
        ("gb10", "Negative predictions and clipping", f"train={diag.loc['train','negative_prediction_count']}; validation={diag.loc['validation','negative_prediction_count']}", "prediction_diagnostics.csv", "Did clipping change predictions in either split?", "Clipping is a reporting policy and does not alter estimator fitting."),
        ("gb11", "Transformed feature importance", importances.head(10)[["transformed_feature_name", "importance"]].to_dict(orient="records"), FEATURE_IMPORTANCES_NAME, "Which top transformed columns should be discussed, considering one-hot encoding?", "Impurity importance is not causal and can be biased."),
        ("gb12", "Grouped candidate importance", grouped.head(10)[["candidate_feature", "importance"]].to_dict(orient="records"), GROUPED_IMPORTANCES_NAME, "How does aggregation change interpretation across the 20 candidates?", "Aggregation does not remove correlated-feature bias."),
        ("gb13", "Stage tree complexity", {"max_depth_min_mean_max": tree_summary, "node_count_mean": float(trees.node_count.mean())}, TREE_STATISTICS_NAME, "What do stage-tree sizes describe about this fixed ensemble?", "Depth or node count alone does not prove overfitting."),
        ("gb14", "Actual versus predicted and residuals", {"n": len(validation_predictions), "mae": float(val.mae), "rmse": float(val.rmse)}, "validation_predictions.csv", "Where do residual patterns or large errors appear in the validation plot?", "Only validation; outliers are retained."),
        ("gb15", "Staged metrics", staged.query("split == 'validation'").tail(1)[["stage", "clipped_mae"]].to_dict(orient="records"), STAGED_METRICS_NAME, "How should the full fixed-stage curve be described without choosing a stage?", "No stage was selected using validation."),
        ("gb16", "Scope and transfer limits", "UCI Washington D.C. hourly observations, 2011–2012; test not evaluated", "training_report.json", "What additional data and checks are needed before operational use elsewhere or in later years?", "Historical data do not demonstrate future or city-to-city transfer."),
    ]
    return pd.DataFrame([
        {"observation_id": item[0], "topic": item[1], "evidence": json.dumps(_json_safe(item[2]), ensure_ascii=False),
         "source_artifact": item[3], "split": "train/validation" if item[0] not in ("gb01", "gb02", "gb03", "gb04", "gb05", "gb06", "gb07", "gb14", "gb15") else "validation",
         "guiding_question": item[4], "interpretation_caution": item[5],
         "student_observation": "", "student_review_status": "pending_student_review"}
        for item in topics
    ])


def _merge_gradient_boosting_observations(generated: pd.DataFrame, path: Path) -> pd.DataFrame:
    if not path.exists():
        return generated
    previous = pd.read_csv(path, keep_default_na=False)
    required = {"observation_id", "student_observation", "student_review_status"}
    if not required.issubset(previous.columns) or previous.observation_id.duplicated().any():
        raise ValueError("Existing student observations cannot be safely preserved.")
    prior = previous.set_index("observation_id")
    result = generated.copy()
    for col in ("student_observation", "student_review_status"):
        old = prior[col].to_dict()
        result[col] = [old.get(key, result.iloc[i][col]) for i, key in enumerate(result.observation_id)]
    return result


def _create_gradient_boosting_figures(
    metrics: pd.DataFrame, baseline: pd.DataFrame, comparison: pd.DataFrame,
    predictions: pd.DataFrame, detailed: pd.DataFrame, grouped: pd.DataFrame,
    trees: pd.DataFrame, loss: pd.DataFrame, staged: pd.DataFrame,
    diagnostics: pd.DataFrame, validation_start: pd.Timestamp,
) -> list[Path]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    navy, blue, green, orange = "#17365D", "#4472C4", "#70AD47", "#ED7D31"
    source = "Nguồn: UCI Bike Sharing | Tập train/validation theo biểu đồ"
    paths: list[Path] = []

    def save(fig: plt.Figure, idx: int) -> None:
        fig.text(.01, .01, source, fontsize=8, color="#555555")
        fig.tight_layout(rect=(0, .04, 1, 1))
        path = FIGURES_DIR / FIGURE_NAMES[idx - 1]
        fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    # 01 Validation MAE comparison
    vals = [(r.reference_baseline, r.candidate_mae) for r in baseline.query("split == 'validation'").itertuples()]
    for model_name in ("Linear Regression", "Random Forest"):
        model_row = comparison.loc[
            (comparison["split"] == "validation")
            & (comparison["reference_model"] == model_name)
        ].iloc[0]
        vals.append((model_name, float(model_row["reference_mae"])))
    gb = metrics.query("split == 'validation' and prediction_type == 'clipped'").iloc[0]
    vals.append(("Gradient Boosting clipped", float(gb.mae)))
    fig, ax = plt.subplots(figsize=(10, 6)); labels=[x[0] for x in vals]; numbers=[x[1] for x in vals]
    bars=ax.bar(labels,numbers,color=[blue,blue,blue,navy,orange,green]); ax.axhline(float(baseline.query("split == 'validation' and reference_baseline == 'Hourly Mean'").iloc[0].reference_mae)*.8,color=orange,ls="--",label="Hourly Mean −20% target")
    ax.bar_label(bars,fmt="%.1f"); ax.set_ylabel("Validation MAE (rides/hour; lower is better)");ax.set_title("Gradient Boosting: validation MAE comparison");ax.tick_params(axis="x",rotation=15);ax.legend();save(fig,1)
    # 02 metrics panels
    fig, axes=plt.subplots(1,3,figsize=(13,5));
    for ax,metric in zip(axes,["mae","rmse","r2"]):
        model_vals=[]
        for model in ["Linear Regression","Random Forest","Gradient Boosting"]:
            for split in ["train","validation"]:
                if model=="Gradient Boosting": val=float(metrics.query("split == @split and prediction_type == 'clipped'").iloc[0][metric])
                else:
                    # Candidate-reference comparison stores only MAE; load references from report source in runner-attached attrs.
                    ref= comparison.attrs.get("metrics",{}).get(model,{}).get(split,{})
                    val=float(ref.get(metric,np.nan))
                model_vals.append(val)
        x=np.arange(3); w=.36; ax.bar(x-w/2,[model_vals[i*2] for i in range(3)],w,label="Train",color=blue);ax.bar(x+w/2,[model_vals[i*2+1] for i in range(3)],w,label="Validation",color=orange);ax.set_xticks(x,["Linear\nRegression","Random\nForest","Gradient\nBoosting"]);ax.set_title(metric.upper());ax.legend(fontsize=8)
    fig.suptitle("Clipped train and validation metrics");save(fig,2)
    # 03 actual-predicted
    fig,ax=plt.subplots(figsize=(7,7));ax.scatter(predictions.actual,predictions.clipped_prediction,s=10,alpha=.35,color=blue);lo=min(predictions.actual.min(),predictions.clipped_prediction.min());hi=max(predictions.actual.max(),predictions.clipped_prediction.max());ax.plot([lo,hi],[lo,hi],ls="--",color=orange);ax.set(xlabel="Actual (rides/hour)",ylabel="Gradient Boosting clipped prediction",title="Validation: actual vs predicted");ax.set_aspect("equal",adjustable="box");ax.text(.03,.97,f"n={len(predictions)} | MAE={gb.mae:.2f} | RMSE={gb.rmse:.2f} | R²={gb.r2:.3f}",transform=ax.transAxes,va="top",bbox={"facecolor":"white","alpha":.8});save(fig,3)
    # 04 first calendar week
    week_end=validation_start+pd.Timedelta(days=7); part=predictions.loc[(predictions.timestamp>=validation_start)&(predictions.timestamp<week_end)].copy();part=part.sort_values("timestamp")
    fig,ax=plt.subplots(figsize=(13,5));ax.plot(part.timestamp,part.actual,label="Actual",color=navy,lw=1.3);ax.plot(part.timestamp,part.clipped_prediction,label="Gradient Boosting",color=green);ax.plot(part.timestamp,part.hourly_mean_prediction,label="Hourly Mean",color=orange,alpha=.8);ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %Hh"));ax.legend(ncol=3);ax.set(title="First seven calendar days of validation",ylabel="Rides/hour",xlabel="Timestamp");save(fig,4)
    # 05 top transformed importance
    top=detailed.nsmallest(20,"rank").sort_values("importance");fig,ax=plt.subplots(figsize=(10,8));ax.barh(top.transformed_feature_name,top.importance,color=blue);ax.set(xlabel="Impurity-based importance",title="Top 20 transformed columns (not causal effects)");save(fig,5)
    # 06 grouped candidates
    g=grouped.sort_values("importance");fig,ax=plt.subplots(figsize=(10,8));ax.barh(g.candidate_feature,g.importance,color=[green if x in g.loc[g.feature_origin=='engineered','candidate_feature'].tolist() else blue for x in g.candidate_feature]);ax.set(xlabel="Summed importance",title="Importance grouped across 20 candidate features");save(fig,6)
    # 07 residual distribution
    fig,ax=plt.subplots(figsize=(9,5));ax.hist(predictions.residual,bins=50,color=blue,alpha=.85);ax.axvline(0,color=orange,ls="--");ax.set(xlabel="Actual − clipped prediction (rides/hour)",ylabel="Count",title="Validation residual distribution; all observations retained");save(fig,7)
    # 08 training loss
    fig,ax=plt.subplots(figsize=(9,5));ax.plot(loss.stage,loss.training_loss,color=navy);ax.set(xlabel="Boosting stage",ylabel="Estimator internal training loss",title="Training loss (not MAE/RMSE or validation loss)");save(fig,8)
    # 09 staged validation MAE; descriptive, no stage choice
    fig,ax=plt.subplots(figsize=(9,5));
    for split,color in [("train",blue),("validation",orange)]:
        q=staged.query("split == @split");ax.plot(q.stage,q.clipped_mae,label=split.capitalize(),color=color)
    ax.set(xlabel="Fixed boosting stage",ylabel="Clipped MAE (rides/hour)",title="Staged MAE diagnostics; no stage selected");ax.legend();save(fig,9)
    # 10 tree complexity
    fig,axes=plt.subplots(1,2,figsize=(11,5));axes[0].hist(trees.max_depth,bins=np.arange(trees.max_depth.min(),trees.max_depth.max()+2)-.5,color=green);axes[0].set(xlabel="Depth",ylabel="Stage count",title="Tree depth");axes[1].scatter(trees.node_count,trees.leaf_count,color=blue,alpha=.8);axes[1].set(xlabel="Node count",ylabel="Leaf count",title="Stage tree size");fig.suptitle("Gradient Boosting stage tree statistics");save(fig,10)
    # 11 raw/clipped metrics; diagnostics include negative rates
    fig,axes=plt.subplots(1,3,figsize=(12,4));
    for ax,metric in zip(axes,["mae","rmse","r2"]):
        q=metrics.pivot(index="split",columns="prediction_type",values=metric);x=np.arange(2);w=.35;ax.bar(x-w/2,q.raw,w,label="Raw",color=blue);ax.bar(x+w/2,q.clipped,w,label="Clipped",color=green);ax.set_xticks(x,["Train","Validation"]);ax.set_title(metric.upper());ax.legend(fontsize=8)
    counts=diagnostics.set_index("split")[["negative_prediction_count","negative_prediction_pct"]]
    note="Negative predictions: " + "; ".join(f"{split} {int(row.negative_prediction_count)} ({row.negative_prediction_pct:.3f}%)" for split,row in counts.iterrows())
    fig.suptitle("Raw and clipped metrics\n"+note,fontsize=11);save(fig,11)
    return paths


def run_gradient_boosting_reporting() -> dict[str, Any]:
    """Reconstruct once on train, verify saved results, and build 6D.3 outputs."""
    training_paths = [OUTPUT_DIR / name for name in ARTIFACT_NAMES]
    missing = [p.name for p in training_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Required original 6D.2 artifacts missing: {missing}")
    original_hashes = {p.name: _sha256(p) for p in training_paths}
    saved_metrics = pd.read_csv(OUTPUT_DIR / METRICS_NAME)
    saved_predictions = pd.read_csv(OUTPUT_DIR / VALIDATION_PREDICTIONS_NAME, parse_dates=["timestamp"])
    saved_report = json.loads((OUTPUT_DIR / TRAINING_REPORT_NAME).read_text(encoding="utf-8"), parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
    if len(saved_metrics) != 4 or set(saved_metrics.split) != {"train", "validation"}:
        raise ValueError("Original training metrics are not the expected four train/validation rows.")
    if len(saved_predictions) != EXPECTED_SPLIT_ROWS["validation"] or saved_predictions.timestamp.duplicated().any():
        raise ValueError("Original validation prediction artifact failed row/timestamp checks.")
    for name in (BASELINE_COMPARISON_NAME, MODEL_COMPARISON_NAME, PREDICTION_DIAGNOSTICS_NAME, TRAINING_DIAGNOSTICS_NAME, GENERALIZATION_NAME):
        if not (OUTPUT_DIR / name).is_file():
            raise FileNotFoundError(f"Required original training artifact missing: {name}")

    dataset_sha = _sha256(CLEANED_HOUR_DATA_PATH)
    if saved_report.get("dataset", {}).get("sha256") != dataset_sha:
        raise ValueError("Cleaned dataset fingerprint differs from 6D.2 report.")
    boundaries = load_temporal_boundaries(EDA_SCOPE_PATH)
    cleaned = load_cleaned_data(CLEANED_HOUR_DATA_PATH)
    timestamp = cleaned.timestamp
    masks = {s: timestamp.between(boundaries[s]["start_timestamp"], boundaries[s]["end_timestamp"], inclusive="both") for s in ("train", "validation", "test")}
    counts = {s: int(mask.sum()) for s, mask in masks.items()}
    if counts != EXPECTED_SPLIT_ROWS:
        raise ValueError(f"Temporal row counts changed: {counts}.")
    # Only timestamp metadata is obtained for test. Never create a test frame, X/y, predictions, or metrics.
    test_times = timestamp.loc[masks["test"]]
    train = cleaned.loc[masks["train"]].copy(deep=True)
    validation = cleaned.loc[masks["validation"]].copy(deep=True)
    raw_schema = list(FEATURE_ORDER)
    X_train, y_train = train.loc[:, raw_schema].copy(), train.cnt.copy()
    X_validation, y_validation = validation.loc[:, raw_schema].copy(), validation.cnt.copy()
    if not X_train.index.equals(y_train.index) or not X_validation.index.equals(y_validation.index):
        raise ValueError("Train/validation X/y index mismatch.")
    feature_schema = json.loads(ENGINEERED_FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
    if list(saved_report["feature_schema"]["candidate_features"]) != feature_schema["all_feature_columns"]:
        raise ValueError("Candidate feature schema differs from training artifact.")

    fit_started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline = fit_gradient_boosting(X_train, y_train)
    reconstruction_fit_seconds = time.perf_counter() - fit_started
    check_is_fitted(pipeline)
    train_out = predict_gradient_boosting_with_diagnostics(pipeline, X_train)
    validation_out = predict_gradient_boosting_with_diagnostics(pipeline, X_validation)
    for split, target, output in (("train", y_train, train_out), ("validation", y_validation, validation_out)):
        evaluated = evaluate_gradient_boosting(target, output["raw_prediction"], output["clipped_prediction"], split=split)
        saved_group = saved_metrics.loc[saved_metrics.split == split]
        for kind in ("raw", "clipped"):
            new = evaluated[f"{kind}_metrics"]
            old = saved_group.loc[saved_group.prediction_type == kind].iloc[0]
            for key in ("mae", "rmse", "r2"):
                if not np.isclose(float(new[key]), float(old[key]), rtol=1e-10, atol=1e-10):
                    raise ValueError(f"Reconstruction metric mismatch: {split}/{kind}/{key}.")
    if not np.array_equal(validation_out["raw_prediction"].to_numpy(), saved_predictions.raw_prediction.to_numpy()):
        if not np.allclose(validation_out["raw_prediction"].to_numpy(), saved_predictions.raw_prediction.to_numpy(), rtol=1e-10, atol=1e-10):
            raise ValueError("Reconstructed validation predictions differ from original 6D.2 artifact.")

    prep = pipeline.named_steps["preprocessing"]
    Xtr = prep.transform(X_train); Xva = prep.transform(X_validation)
    if not sp.issparse(Xtr) or not sp.issparse(Xva):
        raise TypeError("Expected the original tree preprocessing output to remain sparse.")
    estimator = pipeline.named_steps["regressor"]
    names = np.asarray(prep.get_feature_names_out(), dtype=str)
    importance = np.asarray(estimator.feature_importances_, dtype=float)
    if len(names) != Xtr.shape[1] or importance.shape != (Xtr.shape[1],):
        raise ValueError("Transformed feature names/importance do not align with preprocessing columns.")
    detailed, grouped = build_feature_importance_frames(names, importance, feature_schema, raw_schema)
    detailed = detailed.rename(columns={"engineered_feature_name":"candidate_feature"})
    detailed["source_feature"] = detailed["candidate_feature"]
    grouped = grouped.rename(columns={"engineered_feature_name":"candidate_feature", "total_importance":"importance"})
    trees = build_gradient_boosting_tree_statistics(estimator)
    loss_values = np.asarray(estimator.train_score_, dtype=float)
    if loss_values.size != int(estimator.n_estimators_) or not np.isfinite(loss_values).all():
        raise ValueError("Estimator train_score_ is missing, non-finite, or inconsistent with fitted stages.")
    # sklearn exposes the configured loss as a string parameter (``loss``); it
    # does not provide a fitted ``loss_`` attribute in the installed version.
    loss_name = str(estimator.loss)
    loss = pd.DataFrame({"stage": np.arange(1, len(loss_values)+1), "training_loss": loss_values, "loss_name": loss_name})
    staged = build_staged_metric_table(estimator, Xtr, y_train, Xva, y_validation)
    last = staged.query("split == 'validation'").iloc[-1]
    if not np.isclose(last.clipped_mae, float(saved_metrics.query("split == 'validation' and prediction_type == 'clipped'").iloc[0].mae), rtol=1e-10, atol=1e-10):
        raise ValueError("Final staged prediction does not match saved validation metric.")

    baseline = pd.read_csv(OUTPUT_DIR / BASELINE_COMPARISON_NAME)
    model_comp = pd.read_csv(OUTPUT_DIR / MODEL_COMPARISON_NAME)
    gen = pd.read_csv(OUTPUT_DIR / GENERALIZATION_NAME)
    diagnostics = pd.read_csv(OUTPUT_DIR / PREDICTION_DIAGNOSTICS_NAME)
    # Add LR/RF metric values to chart attrs using their already verified model-comparison artifact and source metrics.
    model_comp.attrs["metrics"] = {}
    for model_name, path in (("Linear Regression", PROJECT_ROOT / "outputs/models/linear_regression/linear_regression_metrics.csv"), ("Random Forest", PROJECT_ROOT / "outputs/models/random_forest/random_forest_metrics.csv")):
        ref = pd.read_csv(path)
        model_comp.attrs["metrics"][model_name] = {spn: ref.query("split == @spn and prediction_type == 'clipped'").iloc[0].to_dict() for spn in ("train","validation")}
    # Original predictions artifact has all comparison columns and is validated by the 6D.2 runner.
    predictions = saved_predictions.copy()
    val_metrics = saved_metrics.query("split == 'validation' and prediction_type == 'clipped'").iloc[0]
    computed = calculate_regression_metrics(predictions.actual, predictions.clipped_prediction)
    for metric in ("mae","rmse","r2"):
        if not np.isclose(float(computed[metric]),float(val_metrics[metric]),rtol=1e-10,atol=1e-10): raise ValueError(f"Saved prediction metric mismatch: {metric}.")
    trees_summary = {col: {"min": float(trees[col].min()), "mean": float(trees[col].mean()), "max": float(trees[col].max())} for col in ("max_depth","node_count","leaf_count")}
    figures = _create_gradient_boosting_figures(saved_metrics, baseline, model_comp, predictions, detailed, grouped, trees, loss, staged, diagnostics, pd.Timestamp(boundaries["validation"]["start_timestamp"]))
    observations_path = OUTPUT_DIR / OBSERVATIONS_NAME
    observations = _merge_gradient_boosting_observations(_gradient_boosting_observations(saved_metrics, baseline, model_comp, gen, detailed, grouped, trees, predictions, staged), observations_path)
    frames = {
        FEATURE_IMPORTANCES_NAME: detailed,
        GROUPED_IMPORTANCES_NAME: grouped,
        TREE_STATISTICS_NAME: trees,
        TRAINING_LOSS_NAME: loss,
        STAGED_METRICS_NAME: staged,
        GENERALIZATION_COMPARISON_NAME: gen,
        OBSERVATIONS_NAME: observations,
    }
    for name, frame in frames.items():
        frame.to_csv(OUTPUT_DIR / name, index=False, encoding="utf-8")
    figure_checks=[]
    for path in figures:
        with Image.open(path) as im:
            dpi=im.info.get("dpi")
            if im.format!="PNG" or im.width<800 or im.height<500: raise ValueError(f"Invalid plot size or format: {path.name}")
            if dpi and not all(math.isclose(float(v),300.0,abs_tol=1.0) for v in dpi[:2]): raise ValueError(f"Unexpected DPI: {path.name}")
            figure_checks.append({"path":path.relative_to(PROJECT_ROOT).as_posix(),"width":im.width,"height":im.height,"dpi":dpi})
    pending = []
    register = pd.read_csv(FEATURE_DECISION_REGISTER_PATH, keep_default_na=False)
    if len(register)==20: pending.append("Final academic decisions for candidate features remain with the group.")
    report = {
        "project":"BikeSharingForecast", "model":"GradientBoostingRegressor", "initial_experiment_reporting":True,
        "reconstruction":{"performed":True,"fit_count":1,"fit_scope":"train only","fit_seconds_this_reporting_run":reconstruction_fit_seconds,"original_fit_seconds_preserved":saved_report["training_diagnostics"]["fit_time_seconds"],"validation_prediction_max_abs_difference":float(np.max(np.abs(validation_out["raw_prediction"].to_numpy()-saved_predictions.raw_prediction.to_numpy()))),"metrics_tolerance":{"rtol":1e-10,"atol":1e-10},"fit_warnings":[f"{w.category.__name__}: {w.message}" for w in caught]},
        "environment":{"python":platform.python_version(),"scikit_learn":sklearn.__version__},
        "dataset":{"sha256":dataset_sha,"source":"UCI Bike Sharing, cleaned project copy","rows":len(cleaned)},
        "temporal_scope":{"train":saved_report["temporal_split"]["train"],"validation":saved_report["temporal_split"]["validation"],"test_metadata_only":{"row_count":len(test_times),"start":test_times.min(),"end":test_times.max()},"test_evaluated":False},
        "metrics_source":METRICS_NAME,"metrics":saved_metrics.to_dict(orient="records"),
        "transformed_feature_count":len(names),"transformed_feature_names":names.tolist(),
        "feature_importance":{"count":len(detailed),"sum":float(detailed.importance.sum()),"top10":detailed.head(10).to_dict(orient="records"),"grouped_top10":grouped.head(10).to_dict(orient="records"),"limitations":["Impurity-based importance can favor features with more split opportunities.","Correlated features can share or mask importance.","One-hot aggregation does not eliminate bias.","Importance is not causal evidence; no permutation importance or feature selection was performed."]},
        "tree_statistics":{"stage_count":len(trees),"summary":trees_summary,"depth_limit_from_configuration":3},
        "training_loss":{"stage_count":len(loss),"loss_name":loss_name,"last_value":float(loss.training_loss.iloc[-1]),"interpretation":"Estimator's internal training loss; not MAE/RMSE or validation loss."},
        "staged_diagnostics":{"generated":True,"rows":len(staged),"splits":["train","validation"],"stage_selection_performed":False,"final_validation_clipped_mae":float(last.clipped_mae)},
        "generalization_comparison":gen.to_dict(orient="records"),"figures":figure_checks,
        "artifacts":[*(p.relative_to(PROJECT_ROOT).as_posix() for p in [OUTPUT_DIR/name for name in REPORTING_ARTIFACT_NAMES if name!=REPORT_NAME]),*(p.relative_to(PROJECT_ROOT).as_posix() for p in figures)],
        "known_limitations":["Historical Washington D.C. 2011–2012 dataset; no evidence of transfer to other locations or future years.","Test split was not evaluated.","No CV, tuning, stage selection, feature selection, or permutation importance.","Random Forest handoff remains pending; its saved artifacts are used only for the documented initial comparison.","Evidence-changed features lack a historical snapshot; no old evidence was reconstructed.","Feature-importance interpretations remain for student review."],
        "pending_student_decisions":pending,"student_review":{"observation_count":len(observations),"student_observation_written_by_ai":False},
        "test_evaluated":False,"tuning_completed":False,"cross_validation_completed":False,"feature_selection_completed":False,"model_exported":False,"academic_acceptance":False,
    }
    _write_json(OUTPUT_DIR/REPORT_NAME,report)
    after={p.name:_sha256(p) for p in training_paths}
    if after != original_hashes: raise RuntimeError("An original 6D.2 training artifact changed during reporting.")
    report["original_training_artifacts_unchanged"] = True
    _write_json(OUTPUT_DIR/REPORT_NAME,report)
    return {"report":report,"figure_paths":figures,"feature_importances":detailed,"grouped_importances":grouped,"tree_statistics":trees,"staged_metrics":staged}


def main(argv: list[str] | None = None) -> None:
    parser=argparse.ArgumentParser(description="Gradient Boosting reporting (train-only reconstruction)")
    parser.add_argument("--build-report",action="store_true",help="Reconstruct once on train, verify originals, and build reporting outputs.")
    args=parser.parse_args(argv)
    if not args.build_report:
        raise SystemExit("Use --build-report to create Gradient Boosting reporting artifacts.")
    result=run_gradient_boosting_reporting()
    print(f"Reconstruction fit count: 1 (train only); figures: {len(result['figure_paths'])}; staged rows: {len(result['staged_metrics'])}")
    print(f"Report: {(OUTPUT_DIR/REPORT_NAME).relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
