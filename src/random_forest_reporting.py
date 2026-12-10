"""Run and report the first, train-only-fitted Random Forest experiment."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import time
import warnings
import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn

from src.config import (
    BASELINE_METRICS_PATH,
    BASELINE_VALIDATION_PREDICTIONS_PATH,
    CLEANED_HOUR_DATA_PATH,
    EDA_SCOPE_PATH,
    ENGINEERED_FEATURE_SCHEMA_PATH,
    FEATURE_SCHEMA_PATH,
    PROJECT_ROOT,
)
from src.data_splitting import FEATURE_ORDER, load_temporal_boundaries
from src.eda import load_cleaned_data
from src.linear_regression_model import METRIC_PATH as LINEAR_METRICS_PATH
from src.linear_regression_model import VALIDATION_PREDICTIONS_PATH as LINEAR_VALIDATION_PATH
from src.metrics import calculate_mae_improvement
from src.random_forest_model import (
    DEFAULT_RANDOM_FOREST_PARAMS,
    evaluate_random_forest,
    fit_random_forest,
    predict_random_forest_with_diagnostics,
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models" / "random_forest"
METRICS_PATH = OUTPUT_DIR / "random_forest_metrics.csv"
BASELINE_COMPARISON_PATH = OUTPUT_DIR / "random_forest_baseline_comparison.csv"
LINEAR_COMPARISON_PATH = OUTPUT_DIR / "random_forest_linear_comparison.csv"
VALIDATION_PREDICTIONS_PATH = OUTPUT_DIR / "random_forest_validation_predictions.csv"
PREDICTION_DIAGNOSTICS_PATH = OUTPUT_DIR / "random_forest_prediction_diagnostics.csv"
TRAINING_DIAGNOSTICS_PATH = OUTPUT_DIR / "random_forest_training_diagnostics.csv"
TRAINING_REPORT_PATH = OUTPUT_DIR / "random_forest_training_report.json"
FEATURE_IMPORTANCES_PATH = OUTPUT_DIR / "random_forest_feature_importances.csv"
GROUPED_IMPORTANCES_PATH = OUTPUT_DIR / "random_forest_grouped_feature_importances.csv"
TREE_STATISTICS_PATH = OUTPUT_DIR / "random_forest_tree_statistics.csv"
GENERALIZATION_PATH = OUTPUT_DIR / "random_forest_generalization_comparison.csv"
OBSERVATIONS_PATH = OUTPUT_DIR / "random_forest_observations.csv"
REPORT_PATH = OUTPUT_DIR / "random_forest_report.json"
FIGURES_DIR = OUTPUT_DIR / "figures"
FIGURE_NAMES = (
    "01_validation_mae_comparison.png",
    "02_train_validation_metrics.png",
    "03_actual_vs_predicted.png",
    "04_validation_first_week_predictions.png",
    "05_top20_feature_importances.png",
    "06_grouped_feature_importances.png",
    "07_validation_residual_distribution.png",
    "08_tree_depth_distribution.png",
    "09_tree_complexity.png",
    "10_raw_vs_clipped_metrics.png",
)
PROTECTED_RF_ARTIFACT_NAMES = (
    "random_forest_metrics.csv",
    "random_forest_baseline_comparison.csv",
    "random_forest_linear_comparison.csv",
    "random_forest_validation_predictions.csv",
    "random_forest_prediction_diagnostics.csv",
    "random_forest_training_diagnostics.csv",
    "random_forest_training_report.json",
)

EXPECTED_COUNTS = {"train": 10437, "validation": 3478, "test": 3464}
BASELINE_NAMES = {
    "global_mean": "global_mean_prediction",
    "hourly_mean": "hourly_mean_prediction",
    "hour_workingday_mean": "hour_workingday_prediction",
}
BASELINE_LABELS = {
    "global_mean": "Global Mean",
    "hourly_mean": "Hourly Mean",
    "hour_workingday_mean": "Hour × Workingday Mean",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _json_safe(value: Any) -> Any:
    """Convert numpy/pandas values to strict JSON values; reject non-finite numbers."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Báo cáo JSON không thể chứa NaN hoặc Infinity.")
        return number
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat(sep=" ")
    if isinstance(value, Path):
        return value.as_posix()
    return value


def _write_json(path: Path, report: dict[str, Any]) -> None:
    payload = _json_safe(report)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _as_finite_array(series: pd.Series, label: str) -> np.ndarray:
    values = series.to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(values).all():
        raise ValueError(f"{label} có NaN hoặc Infinity.")
    return values


def build_baseline_comparison(
    baseline_metrics: pd.DataFrame,
    random_forest_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Compare RF clipped MAE to each saved baseline on matching splits."""
    required_base = {"baseline_name", "split", "mae"}
    if not required_base.issubset(baseline_metrics.columns):
        raise ValueError("baseline_metrics.csv thiếu schema cần cho đối chiếu.")
    if set(baseline_metrics["split"].astype(str)) != {"train", "validation"}:
        raise ValueError("Baseline artifact phải chỉ có train/validation; test không được sử dụng.")
    if len(random_forest_metrics) != 4:
        raise ValueError("Random Forest cần đúng bốn dòng raw/clipped cho train/validation.")

    rows: list[dict[str, Any]] = []
    for split in ("train", "validation"):
        candidate_rows = random_forest_metrics.loc[
            (random_forest_metrics["split"] == split)
            & (random_forest_metrics["prediction_type"] == "clipped")
        ]
        if len(candidate_rows) != 1:
            raise ValueError(f"Thiếu duy nhất metric clipped của {split}.")
        candidate = float(candidate_rows.iloc[0]["mae"])
        for baseline_key, prediction_column in BASELINE_NAMES.items():
            base_rows = baseline_metrics.loc[
                (baseline_metrics["split"] == split)
                & (baseline_metrics["baseline_name"] == baseline_key)
            ]
            if len(base_rows) != 1:
                raise ValueError(f"Không tìm thấy duy nhất {baseline_key} trên {split}.")
            reference = float(base_rows.iloc[0]["mae"])
            improvement = calculate_mae_improvement(reference, candidate)
            rows.append(
                {
                    "split": split,
                    "reference_baseline": BASELINE_LABELS[baseline_key],
                    "baseline_prediction_column": prediction_column,
                    "prediction_type": "clipped",
                    "reference_mae": reference,
                    "random_forest_mae": candidate,
                    "mae_difference_rf_minus_baseline": candidate - reference,
                    "improvement_pct": improvement.get("improvement_pct"),
                    "improvement_status": improvement.get("status"),
                }
            )
    return pd.DataFrame(rows)


def build_linear_comparison(
    linear_metrics: pd.DataFrame,
    random_forest_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Compare RF and LR clipped metrics on the same saved splits."""
    required = {"split", "prediction_type", "mae", "rmse", "r2"}
    if not required.issubset(linear_metrics.columns):
        raise ValueError("linear_regression_metrics.csv thiếu schema cần cho đối chiếu.")
    rows: list[dict[str, Any]] = []
    for split in ("train", "validation"):
        left = linear_metrics.loc[
            (linear_metrics["split"] == split)
            & (linear_metrics["prediction_type"] == "clipped")
        ]
        right = random_forest_metrics.loc[
            (random_forest_metrics["split"] == split)
            & (random_forest_metrics["prediction_type"] == "clipped")
        ]
        if len(left) != 1 or len(right) != 1:
            raise ValueError(f"Metrics clipped của LR/RF phải có duy nhất trên {split}.")
        lr, rf = left.iloc[0], right.iloc[0]
        improvement = calculate_mae_improvement(float(lr["mae"]), float(rf["mae"]))
        rows.append(
            {
                "split": split,
                "n_samples": int(rf["n_samples"]),
                "linear_mae": float(lr["mae"]),
                "random_forest_mae": float(rf["mae"]),
                "mae_difference_rf_minus_linear": float(rf["mae"]) - float(lr["mae"]),
                "mae_improvement_pct_vs_linear": improvement.get("improvement_pct"),
                "linear_rmse": float(lr["rmse"]),
                "random_forest_rmse": float(rf["rmse"]),
                "rmse_difference_rf_minus_linear": float(rf["rmse"]) - float(lr["rmse"]),
                "linear_r2": None if pd.isna(lr["r2"]) else float(lr["r2"]),
                "random_forest_r2": None if pd.isna(rf["r2"]) else float(rf["r2"]),
                "r2_difference_rf_minus_linear": (
                    None if pd.isna(lr["r2"]) or pd.isna(rf["r2"])
                    else float(rf["r2"]) - float(lr["r2"])
                ),
                "difference_convention": "RF metric minus Linear Regression metric",
            }
        )
    return pd.DataFrame(rows)


def build_validation_predictions(
    validation: pd.DataFrame,
    predictions: dict[str, Any],
    baseline_predictions: pd.DataFrame,
    linear_predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Join model predictions by timestamp, enforcing one-to-one alignment."""
    actual = validation.loc[:, ["timestamp", "cnt"]].rename(columns={"cnt": "actual"})
    rf = pd.DataFrame(
        {
            "timestamp": validation["timestamp"].to_numpy(copy=True),
            "raw_prediction": predictions["raw_prediction"].to_numpy(copy=True),
            "clipped_prediction": predictions["clipped_prediction"].to_numpy(copy=True),
        }
    )
    baseline_required = {
        "timestamp", "actual_cnt", "global_mean_prediction",
        "hourly_mean_prediction", "hour_workingday_prediction",
    }
    if not baseline_required.issubset(baseline_predictions.columns):
        raise ValueError("Baseline validation prediction thiếu cột.")
    linear_required = {"timestamp", "actual_cnt", "clipped_prediction"}
    if not linear_required.issubset(linear_predictions.columns):
        raise ValueError("Linear Regression validation prediction thiếu cột.")
    base = baseline_predictions.rename(columns={"actual_cnt": "baseline_actual"})
    linear = linear_predictions.loc[:, ["timestamp", "actual_cnt", "clipped_prediction"]].rename(
        columns={"actual_cnt": "linear_actual", "clipped_prediction": "linear_regression_prediction"}
    )
    joined = actual.merge(rf, on="timestamp", validate="one_to_one")
    joined = joined.merge(base, on="timestamp", validate="one_to_one")
    joined = joined.merge(linear, on="timestamp", validate="one_to_one")
    if len(joined) != len(validation) or joined["timestamp"].duplicated().any():
        raise ValueError("Validation predictions bị mất hoặc trùng timestamp.")
    if not np.array_equal(joined["actual"].to_numpy(), joined["baseline_actual"].to_numpy()):
        raise ValueError("Actual Random Forest không khớp actual baseline.")
    if not np.array_equal(joined["actual"].to_numpy(), joined["linear_actual"].to_numpy()):
        raise ValueError("Actual Random Forest không khớp actual Linear Regression.")
    joined = joined.drop(columns=["baseline_actual", "linear_actual"])
    joined["residual"] = joined["actual"] - joined["clipped_prediction"]
    joined["absolute_error"] = np.abs(joined["residual"])
    joined["squared_error"] = np.square(joined["residual"])
    ordered = [
        "timestamp", "actual", "raw_prediction", "clipped_prediction", "residual",
        "absolute_error", "squared_error", "global_mean_prediction",
        "hourly_mean_prediction", "hour_workingday_prediction", "linear_regression_prediction",
    ]
    return joined.loc[:, ordered]


def _fit_tree_diagnostics(estimator: Any) -> dict[str, Any]:
    trees = list(estimator.estimators_)
    if len(trees) != int(estimator.n_estimators):
        raise ValueError("Số cây fitted không khớp n_estimators.")
    stats: dict[str, Any] = {"fitted_tree_count": len(trees)}
    for label, getter in (
        ("depth", lambda tree: tree.tree_.max_depth),
        ("node_count", lambda tree: tree.tree_.node_count),
        ("leaf_count", lambda tree: tree.tree_.n_leaves),
    ):
        values = np.asarray([getter(tree) for tree in trees], dtype=np.float64)
        stats[f"tree_{label}_min"] = int(values.min())
        stats[f"tree_{label}_mean"] = float(values.mean())
        stats[f"tree_{label}_max"] = int(values.max())
    return stats


def run_random_forest_experiment() -> dict[str, Any]:
    """Fit once on train, evaluate train/validation, and export 6 CSV + 1 JSON.

    Test is used only as a time-boundary/row-count partition by the existing
    splitter. No test feature/target statistics, prediction, or metric is made.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Preflight: scope, dataset fingerprint, schemas and prior-model artifacts.
    required_paths = [
        EDA_SCOPE_PATH, FEATURE_SCHEMA_PATH, ENGINEERED_FEATURE_SCHEMA_PATH,
        BASELINE_METRICS_PATH, BASELINE_VALIDATION_PREDICTIONS_PATH,
        LINEAR_METRICS_PATH, LINEAR_VALIDATION_PATH,
        PROJECT_ROOT / "outputs" / "models" / "linear_regression" / "linear_regression_handoff.json",
        PROJECT_ROOT / "outputs" / "models" / "linear_regression" / "linear_regression_final_report.json",
        PROJECT_ROOT / "outputs" / "preprocessing" / "feature_decision_register.csv",
    ]
    missing = [path.relative_to(PROJECT_ROOT).as_posix() for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Thiếu artifact tiền kiểm: {missing}")

    lr_handoff_path = required_paths[7]
    lr_final_path = required_paths[8]
    lr_handoff = json.loads(lr_handoff_path.read_text(encoding="utf-8"))
    lr_final = json.loads(lr_final_path.read_text(encoding="utf-8"))
    if lr_handoff.get("technical_acceptance") is not True or lr_final.get("technical_acceptance") is not True:
        raise ValueError("Linear Regression chưa có technical acceptance trong handoff.")
    if lr_handoff.get("test_evaluated") is not False or lr_final.get("test_evaluated") is not False:
        raise ValueError("Handoff trước ghi nhận test đã đánh giá; dừng để rà soát.")

    dataset_fingerprint = _sha256(CLEANED_HOUR_DATA_PATH)
    expected_fingerprint = lr_handoff.get("dataset_fingerprint", {}).get("sha256", "").upper()
    if not expected_fingerprint or dataset_fingerprint != expected_fingerprint:
        raise ValueError("SHA-256 cleaned dataset không khớp Linear Regression handoff.")

    feature_schema = json.loads(FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
    engineered_schema = json.loads(ENGINEERED_FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
    feature_columns = list(FEATURE_ORDER)
    if feature_schema.get("raw_feature_columns") != feature_columns:
        raise ValueError("Raw feature schema khác thứ tự 11 cột đã xác nhận.")
    expected_engineered = lr_handoff.get("engineered_feature_schema")
    all_features = engineered_schema.get("all_feature_columns")
    if expected_engineered != all_features or len(all_features or []) != 20:
        raise ValueError("Engineered schema không khớp handoff/schema ứng viên 20 đặc trưng.")

    register = pd.read_csv(required_paths[9], keep_default_na=False)
    if len(register) != 20 or set(register["candidate_feature"]) != set(all_features):
        raise ValueError("Feature Decision Register không khớp 20 đặc trưng ứng viên.")
    # Group confirmation for this initial RF run is recorded in its report.
    # Keep the academic register untouched; blank/pending student entries do
    # not invalidate this explicitly scoped experiment decision.
    evidence_changed = register.loc[
        register["review_status"].astype(str).str.contains("evidence_changed", case=False),
        "candidate_feature",
    ].astype(str).tolist()

    baseline_metrics = pd.read_csv(BASELINE_METRICS_PATH)
    baseline_predictions = pd.read_csv(BASELINE_VALIDATION_PREDICTIONS_PATH, parse_dates=["timestamp"])
    linear_metrics = pd.read_csv(LINEAR_METRICS_PATH)
    linear_predictions = pd.read_csv(LINEAR_VALIDATION_PATH, parse_dates=["timestamp"])
    for name, frame in (("baseline metrics", baseline_metrics), ("linear metrics", linear_metrics)):
        if "test" in set(frame["split"].astype(str)):
            raise ValueError(f"{name} chứa metric test; không tiếp tục.")
    if len(baseline_predictions) != EXPECTED_COUNTS["validation"] or len(linear_predictions) != EXPECTED_COUNTS["validation"]:
        raise ValueError("Validation prediction artifact trước đó không có 3,478 dòng.")

    boundaries = load_temporal_boundaries(EDA_SCOPE_PATH)
    cleaned = load_cleaned_data(CLEANED_HOUR_DATA_PATH)
    if "timestamp" not in cleaned or not pd.api.types.is_datetime64_any_dtype(cleaned["timestamp"]):
        raise ValueError("Cleaned data cần cột timestamp dạng datetime để chia theo scope.")
    timestamp = cleaned["timestamp"]
    masks = {
        name: timestamp.between(region["start_timestamp"], region["end_timestamp"], inclusive="both")
        for name, region in boundaries.items()
    }
    membership_count = sum(mask.astype(np.int8) for mask in masks.values())
    if not membership_count.eq(1).all():
        raise ValueError("Temporal boundaries phải gán mỗi timestamp vào đúng một split.")
    sizes = {name: int(mask.sum()) for name, mask in masks.items()}
    if sizes != EXPECTED_COUNTS:
        raise ValueError(f"Temporal split thực tế không khớp số dòng đã xác nhận: {sizes}")
    train = cleaned.loc[masks["train"]].copy(deep=True)
    validation = cleaned.loc[masks["validation"]].copy(deep=True)
    test_timestamps = timestamp.loc[masks["test"]]
    if not train["timestamp"].max() < validation["timestamp"].min() < test_timestamps.min():
        raise ValueError("Thứ tự thời gian train/validation/test không hợp lệ.")
    # Deliberately avoid materializing the test partition: inspect only its timestamps/count.
    test_metadata = {
        "row_count": int(len(test_timestamps)),
        "timestamp_start": test_timestamps.min(),
        "timestamp_end": test_timestamps.max(),
    }

    X_train = train.loc[:, feature_columns].copy(deep=True)
    y_train = train.loc[:, "cnt"].copy(deep=True)
    X_validation = validation.loc[:, feature_columns].copy(deep=True)
    y_validation = validation.loc[:, "cnt"].copy(deep=True)
    if not y_train.index.equals(X_train.index) or not y_validation.index.equals(X_validation.index):
        raise ValueError("X/y index không thẳng hàng.")
    if (y_train < 0).any() or (y_validation < 0).any():
        raise ValueError("cnt train/validation có giá trị âm.")

    fit_warnings: list[str] = []
    fit_started = time.perf_counter()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        pipeline = fit_random_forest(X_train, y_train)
    fit_seconds = time.perf_counter() - fit_started
    fit_warnings = [f"{item.category.__name__}: {item.message}" for item in captured]
    estimator = pipeline.named_steps["regressor"]
    preprocessing = pipeline.named_steps["preprocessing"]
    if int(estimator.n_estimators) != 100:
        raise ValueError("Estimator không dùng cấu hình thí nghiệm 100 cây.")

    train_started = time.perf_counter()
    train_result = predict_random_forest_with_diagnostics(pipeline, X_train)
    train_predict_seconds = time.perf_counter() - train_started
    validation_started = time.perf_counter()
    validation_result = predict_random_forest_with_diagnostics(pipeline, X_validation)
    validation_predict_seconds = time.perf_counter() - validation_started

    train_evaluation = evaluate_random_forest(
        y_train, train_result["raw_prediction"], train_result["clipped_prediction"], split="train"
    )
    validation_evaluation = evaluate_random_forest(
        y_validation, validation_result["raw_prediction"], validation_result["clipped_prediction"], split="validation"
    )
    metric_rows = []
    for evaluation in (train_evaluation, validation_evaluation):
        for prediction_type in ("raw", "clipped"):
            metric = evaluation[f"{prediction_type}_metrics"]
            metric_rows.append({
                "split": evaluation["split"],
                "prediction_type": prediction_type,
                "n_samples": evaluation["n_samples"],
                "mae": metric["mae"],
                "rmse": metric["rmse"],
                "r2": metric["r2"],
                "r2_status": metric.get("r2_status"),
                "primary_for_initial_experiment": prediction_type == "clipped",
                "fit_scope": "train",
                "evaluation_scope": evaluation["split"],
            })
    metrics_frame = pd.DataFrame(metric_rows)

    baseline_comparison = build_baseline_comparison(baseline_metrics, metrics_frame)
    linear_comparison = build_linear_comparison(linear_metrics, metrics_frame)
    validation_predictions = build_validation_predictions(
        validation, validation_result, baseline_predictions, linear_predictions
    )
    diagnostics_frame = pd.DataFrame([
        {"split": "train", **train_result["diagnostics"]},
        {"split": "validation", **validation_result["diagnostics"]},
    ])

    # Transform-only inspection; no fitting or dense conversion is performed.
    transform_started = time.perf_counter()
    transformed_train = preprocessing.transform(X_train)
    transformed_validation = preprocessing.transform(X_validation)
    transform_inspection_seconds = time.perf_counter() - transform_started
    transformed_names = list(preprocessing.get_feature_names_out())
    if transformed_train.shape[1] != transformed_validation.shape[1] or transformed_train.shape[1] != len(transformed_names):
        raise ValueError("Train/validation transformed feature schema không đồng nhất.")
    if not np.isfinite(transformed_train.data if sp.issparse(transformed_train) else transformed_train).all():
        raise ValueError("Train transformed matrix có NaN/Infinity.")
    if not np.isfinite(transformed_validation.data if sp.issparse(transformed_validation) else transformed_validation).all():
        raise ValueError("Validation transformed matrix có NaN/Infinity.")

    tree_stats = _fit_tree_diagnostics(estimator)
    importance = np.asarray(estimator.feature_importances_, dtype=np.float64)
    if importance.size != len(transformed_names) or not np.isfinite(importance).all() or (importance < 0).any():
        raise ValueError("Feature importance không khớp schema hoặc không hợp lệ.")
    importance_sum = float(importance.sum())
    if not math.isclose(importance_sum, 1.0, rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError(f"Tổng feature importance không xấp xỉ 1: {importance_sum}")

    clipped_train_mae = float(metrics_frame.loc[(metrics_frame.split == "train") & (metrics_frame.prediction_type == "clipped"), "mae"].iloc[0])
    clipped_validation_mae = float(metrics_frame.loc[(metrics_frame.split == "validation") & (metrics_frame.prediction_type == "clipped"), "mae"].iloc[0])
    hourly_train_mae = float(baseline_metrics.loc[(baseline_metrics.split == "train") & (baseline_metrics.baseline_name == "hourly_mean"), "mae"].iloc[0])
    hourly_validation_mae = float(baseline_metrics.loc[(baseline_metrics.split == "validation") & (baseline_metrics.baseline_name == "hourly_mean"), "mae"].iloc[0])
    target_mae = hourly_validation_mae * 0.8
    improvement_from_hourly = calculate_mae_improvement(hourly_validation_mae, clipped_validation_mae)
    training_diagnostics = {
        "fit_time_seconds": fit_seconds,
        "train_predict_time_seconds": train_predict_seconds,
        "validation_predict_time_seconds": validation_predict_seconds,
        "transform_shape_inspection_time_seconds": transform_inspection_seconds,
        **tree_stats,
        "transformed_train_rows": int(transformed_train.shape[0]),
        "transformed_validation_rows": int(transformed_validation.shape[0]),
        "transformed_feature_count": int(transformed_train.shape[1]),
        "transformed_train_representation": "CSR sparse" if sp.issparse(transformed_train) else "dense",
        "transformed_validation_representation": "CSR sparse" if sp.issparse(transformed_validation) else "dense",
        "feature_importance_count": int(importance.size),
        "feature_importance_sum": importance_sum,
        "mae_gap_validation_minus_train": clipped_validation_mae - clipped_train_mae,
        "rmse_gap_validation_minus_train": float(metrics_frame.loc[(metrics_frame.split == "validation") & (metrics_frame.prediction_type == "clipped"), "rmse"].iloc[0]) - float(metrics_frame.loc[(metrics_frame.split == "train") & (metrics_frame.prediction_type == "clipped"), "rmse"].iloc[0]),
        "r2_gap_train_minus_validation": float(metrics_frame.loc[(metrics_frame.split == "train") & (metrics_frame.prediction_type == "clipped"), "r2"].iloc[0]) - float(metrics_frame.loc[(metrics_frame.split == "validation") & (metrics_frame.prediction_type == "clipped"), "r2"].iloc[0]),
        "validation_train_mae_ratio": clipped_validation_mae / clipped_train_mae if clipped_train_mae else None,
        "fit_warnings": fit_warnings,
    }

    # Write artifacts only after all preflight, fit and cross-artifact checks pass.
    metrics_frame.to_csv(METRICS_PATH, index=False, encoding="utf-8")
    baseline_comparison.to_csv(BASELINE_COMPARISON_PATH, index=False, encoding="utf-8")
    linear_comparison.to_csv(LINEAR_COMPARISON_PATH, index=False, encoding="utf-8")
    validation_predictions.to_csv(VALIDATION_PREDICTIONS_PATH, index=False, encoding="utf-8", date_format="%Y-%m-%d %H:%M:%S")
    diagnostics_frame.to_csv(PREDICTION_DIAGNOSTICS_PATH, index=False, encoding="utf-8")
    pd.DataFrame([training_diagnostics]).to_csv(TRAINING_DIAGNOSTICS_PATH, index=False, encoding="utf-8")

    report = {
        "project": "BikeSharingForecast",
        "model": "RandomForestRegressor",
        "experiment_stage": "initial_research_experiment",
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
        "dataset": {
            "source": "data/processed/hour_cleaned.csv",
            "sha256": dataset_fingerprint,
            "rows": len(cleaned),
            "columns": len(cleaned.columns),
        },
        "temporal_boundaries": {
            name: {
                "row_count": int(sizes[name]),
                "start_timestamp": (
                    test_metadata["timestamp_start"] if name == "test" else
                    train["timestamp"].min() if name == "train" else validation["timestamp"].min()
                ),
                "end_timestamp": (
                    test_metadata["timestamp_end"] if name == "test" else
                    train["timestamp"].max() if name == "train" else validation["timestamp"].max()
                ),
            }
            for name in ("train", "validation", "test")
        },
        "test_usage": {"metadata_only": True, **test_metadata, "fit": False, "predict": False, "metrics": False},
        "target_column": "cnt",
        "input_feature_columns": feature_columns,
        "engineered_feature_columns": all_features,
        "feature_count_before_encoding": len(all_features),
        "transformed_feature_count": int(transformed_train.shape[1]),
        "transformed_shapes": {"train": list(transformed_train.shape), "validation": list(transformed_validation.shape)},
        "preprocessing": {"categorical": "OneHotEncoder(handle_unknown=ignore)", "numerical": "passthrough", "binary": "passthrough", "representation": training_diagnostics["transformed_train_representation"]},
        "model_configuration": DEFAULT_RANDOM_FOREST_PARAMS,
        "fit_scope": "train only",
        "clipping_policy": "clipped_prediction = max(0, raw_prediction); clipped is primary; raw retained for comparison",
        "primary_metric": "MAE",
        "secondary_metrics": ["RMSE", "R2"],
        "metrics": {"train": train_evaluation, "validation": validation_evaluation},
        "prediction_diagnostics": {"train": train_result["diagnostics"], "validation": validation_result["diagnostics"]},
        "baseline_comparison": baseline_comparison.to_dict(orient="records"),
        "linear_regression_comparison": linear_comparison.to_dict(orient="records"),
        "generalization_diagnostics": training_diagnostics,
        "target_improvement": {
            "reference": "Hourly Mean validation MAE",
            "target_reduction_pct": 20.0,
            "target_validation_mae": target_mae,
            "actual_improvement_pct": improvement_from_hourly.get("improvement_pct"),
            "target_achieved": clipped_validation_mae <= target_mae,
        },
        "feature_importance_check": {"count_matches_transformed_features": importance.size == len(transformed_names), "all_finite_nonnegative": bool(np.isfinite(importance).all() and (importance >= 0).all()), "sum": importance_sum, "interpretation": "technical check only; not causal evidence or final feature selection"},
        "group_decisions": {
            "schema_for_this_initial_random_forest_experiment": "confirmed by group for comparability with initial Linear Regression; this does not approve a final feature set",
            "clipped_prediction_primary": "confirmed by group for this initial experiment",
            "feature_decision_register": "left unchanged; student_decision entries remain as supplied by the group",
            "academic_acceptance": False,
            "evidence_changed_features": evidence_changed,
        },
        "limitations": [
            "One initial configuration only; no cross-validation or hyperparameter tuning.",
            "Test split was not fit, predicted, or evaluated.",
            "Initial comparison is conditional on the shared 20-feature candidate schema and does not establish a final model.",
            "The old evidence snapshot is unavailable for six changed-review entries; prior numeric evidence differences cannot be reconstructed.",
            "Peak-hour feature rules were informed by the full training target before any future temporal CV; fold-level CV may therefore have feature-selection bias.",
            "The dataset covers Washington D.C. in 2011–2012 and historical weather observations may not be available for future operation without forecasts.",
            "Feature importance is model-specific and is not causal evidence.",
        ],
        "artifacts": [
            METRICS_PATH.relative_to(PROJECT_ROOT).as_posix(),
            BASELINE_COMPARISON_PATH.relative_to(PROJECT_ROOT).as_posix(),
            LINEAR_COMPARISON_PATH.relative_to(PROJECT_ROOT).as_posix(),
            VALIDATION_PREDICTIONS_PATH.relative_to(PROJECT_ROOT).as_posix(),
            PREDICTION_DIAGNOSTICS_PATH.relative_to(PROJECT_ROOT).as_posix(),
            TRAINING_DIAGNOSTICS_PATH.relative_to(PROJECT_ROOT).as_posix(),
            TRAINING_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix(),
        ],
        "technical_validation": {"preflight_passed": True, "fit_successful": True, "fit_warnings": fit_warnings, "pipeline_fit_scope": "train only", "test_evaluated": False, "tuning_completed": False, "cross_validation_completed": False, "model_exported": False},
        "student_review": {"academic_acceptance": False, "schema_decision_scope": "initial Random Forest experiment only", "feature_decisions_finalized": False, "student_observations": "group to complete"},
    }
    _write_json(TRAINING_REPORT_PATH, report)
    return report


def map_transformed_feature_name(
    output_name: str,
    feature_groups: dict[str, list[str] | tuple[str, ...]],
) -> tuple[str, str]:
    """Map a real ColumnTransformer output name to its source candidate safely."""
    for group in ("numerical", "binary"):
        prefix = f"{group}__"
        if output_name.startswith(prefix):
            candidate = output_name[len(prefix):]
            if candidate in feature_groups[group]:
                return candidate, group
            raise ValueError(f"Không ánh xạ được output {output_name!r} vào nhóm {group}.")
    prefix = "categorical__"
    if output_name.startswith(prefix):
        stem = output_name[len(prefix):]
        matches = [
            candidate for candidate in feature_groups["categorical"]
            if stem.startswith(f"{candidate}_")
        ]
        if matches:
            # Longest exact schema prefix handles names containing underscores.
            return max(matches, key=len), "categorical"
    raise ValueError(f"Tên transformed feature không thuộc schema đã biết: {output_name!r}")


def build_feature_importance_frames(
    feature_names: list[str] | tuple[str, ...] | np.ndarray,
    importances: np.ndarray,
    engineered_schema: dict[str, Any],
    raw_features: list[str] | tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build transformed and 20-candidate grouped impurity importance tables."""
    names = [str(name) for name in feature_names]
    values = np.asarray(importances, dtype=np.float64)
    if values.ndim != 1 or values.size != len(names) or not names:
        raise ValueError("Feature names và importance phải là vector cùng độ dài, không rỗng.")
    if len(set(names)) != len(names):
        raise ValueError("Tên transformed feature bị trùng.")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Importance phải hữu hạn và không âm.")
    if not math.isclose(float(values.sum()), 1.0, rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError(f"Tổng importance phải xấp xỉ 1; thực tế {values.sum()}.")
    groups = {
        "categorical": list(engineered_schema["categorical_features"]),
        "binary": list(engineered_schema["binary_features"]),
        "numerical": list(engineered_schema["numerical_features"]),
    }
    candidates = list(engineered_schema["all_feature_columns"])
    if set(candidates) != set(groups["categorical"] + groups["binary"] + groups["numerical"]):
        raise ValueError("Ba nhóm feature không phủ đúng schema ứng viên.")

    mapped = [map_transformed_feature_name(name, groups) for name in names]
    order = np.argsort(-values, kind="stable")
    ranked_values = values[order]
    cumulative = np.cumsum(ranked_values) * 100.0
    rank_by_index = {int(index): rank + 1 for rank, index in enumerate(order)}
    cumulative_by_index = {int(index): float(cumulative[rank]) for rank, index in enumerate(order)}
    detailed = pd.DataFrame([
        {
            "transformed_feature_index": index,
            "transformed_feature_name": names[index],
            "engineered_feature_name": mapped[index][0],
            "feature_group": mapped[index][1],
            "importance": float(values[index]),
            "importance_pct": float(values[index] * 100.0),
            "rank": rank_by_index[index],
            "cumulative_importance_pct": cumulative_by_index[index],
        }
        for index in range(len(names))
    ]).sort_values("rank", kind="stable").reset_index(drop=True)

    grouped = detailed.groupby("engineered_feature_name", sort=False).agg(
        transformed_column_count=("transformed_feature_name", "size"),
        total_importance=("importance", "sum"),
        feature_group=("feature_group", "first"),
    )
    grouped = grouped.reindex(candidates)
    grouped["transformed_column_count"] = grouped["transformed_column_count"].fillna(0).astype(int)
    grouped["total_importance"] = grouped["total_importance"].fillna(0.0).astype(float)
    grouped["feature_group"] = grouped["feature_group"].fillna(pd.Series({
        feature: group for group, columns in groups.items() for feature in columns
    }))
    grouped["feature_origin"] = ["original" if feature in raw_features else "engineered" for feature in grouped.index]
    grouped["feature_type"] = grouped["feature_group"]
    grouped["importance_pct"] = grouped["total_importance"] * 100.0
    grouped = grouped.reset_index(names="engineered_feature_name")
    grouped = grouped.sort_values("total_importance", ascending=False, kind="stable").reset_index(drop=True)
    grouped["rank"] = np.arange(1, len(grouped) + 1)
    if len(grouped) != len(candidates) or int(grouped["transformed_column_count"].sum()) != len(names):
        raise ValueError("Grouped importance không phủ 20 ứng viên hoặc đếm trùng transformed column.")
    if not math.isclose(float(grouped["total_importance"].sum()), float(values.sum()), rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError("Tổng grouped importance không khớp tổng importance chi tiết.")
    return detailed, grouped


def build_tree_statistics(estimator: Any) -> pd.DataFrame:
    """Return one actual structural-statistics row per fitted decision tree."""
    rows = []
    for index, tree_estimator in enumerate(estimator.estimators_):
        tree = tree_estimator.tree_
        rows.append({
            "tree_index": index,
            "max_depth": int(tree.max_depth),
            "node_count": int(tree.node_count),
            "leaf_count": int(tree.n_leaves),
        })
    result = pd.DataFrame(rows)
    if result.empty or result["tree_index"].duplicated().any():
        raise ValueError("Danh sách cây fitted rỗng hoặc tree_index bị trùng.")
    if (result[["max_depth", "node_count", "leaf_count"]] < 0).any().any():
        raise ValueError("Tree statistics chứa giá trị âm.")
    if (result["leaf_count"] > result["node_count"]).any():
        raise ValueError("leaf_count không thể lớn hơn node_count.")
    return result


def build_generalization_comparison(metrics: pd.DataFrame) -> pd.DataFrame:
    """Compare train/validation clipped metrics for LR and RF without thresholds."""
    rows = []
    for model_name in ("Linear Regression", "Random Forest"):
        model_column = "linear" if model_name == "Linear Regression" else "random_forest"
        values: dict[str, float] = {}
        for split in ("train", "validation"):
            row = metrics.loc[
                (metrics["model_name"] == model_name)
                & (metrics["split"] == split)
                & (metrics["prediction_type"] == "clipped")
            ]
            if len(row) != 1:
                raise ValueError(f"Thiếu clipped metric duy nhất: {model_name}/{split}.")
            item = row.iloc[0]
            values[f"{split}_mae"] = float(item["mae"])
            values[f"{split}_rmse"] = float(item["rmse"])
            values[f"{split}_r2"] = float(item["r2"])
        rows.append({
            "model_name": model_name,
            "train_mae": values["train_mae"],
            "validation_mae": values["validation_mae"],
            "mae_gap": values["validation_mae"] - values["train_mae"],
            "validation_train_mae_ratio": values["validation_mae"] / values["train_mae"] if values["train_mae"] else None,
            "train_rmse": values["train_rmse"],
            "validation_rmse": values["validation_rmse"],
            "rmse_gap": values["validation_rmse"] - values["train_rmse"],
            "train_r2": values["train_r2"],
            "validation_r2": values["validation_r2"],
            "r2_gap": values["train_r2"] - values["validation_r2"],
        })
    return pd.DataFrame(rows)


def merge_student_observations(
    generated: pd.DataFrame,
    existing_path: Path = OBSERVATIONS_PATH,
) -> pd.DataFrame:
    """Preserve any student-authored observations/statuses when regenerating."""
    if not existing_path.exists():
        result = generated.copy(deep=True)
        result["student_observation"] = ""
        result["student_status"] = "pending_student_review"
        return result
    previous = pd.read_csv(existing_path, keep_default_na=False)
    required = {"observation_id", "student_observation", "student_status"}
    if not required.issubset(previous.columns):
        raise ValueError("Bảng observations cũ thiếu cột student cần bảo toàn.")
    if previous["observation_id"].duplicated().any():
        raise ValueError("observation_id trong bảng cũ bị trùng.")
    result = generated.copy(deep=True)
    result["student_observation"] = ""
    result["student_status"] = "pending_student_review"
    prior = previous.set_index("observation_id")
    for index, row in result.iterrows():
        observation_id = row["observation_id"]
        if observation_id in prior.index:
            result.at[index, "student_observation"] = prior.at[observation_id, "student_observation"]
            result.at[index, "student_status"] = prior.at[observation_id, "student_status"]
        else:
            result.at[index, "student_observation"] = ""
            result.at[index, "student_status"] = "pending_student_review"
    return result


def _figure_source(fig: plt.Figure, scope: str) -> None:
    fig.text(0.01, 0.008, f"Nguồn: UCI Bike Sharing | Phạm vi: {scope}", fontsize=8, color="#333333")


def _save_figure(fig: plt.Figure, path: Path, scope: str) -> None:
    _figure_source(fig, scope)
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def create_random_forest_figures(
    *,
    metrics: pd.DataFrame,
    baseline_comparison: pd.DataFrame,
    validation_predictions: pd.DataFrame,
    importances: pd.DataFrame,
    grouped_importances: pd.DataFrame,
    tree_statistics: pd.DataFrame,
    figures_dir: Path,
    validation_start: pd.Timestamp,
    diagnostics: pd.DataFrame,
) -> list[Path]:
    """Create the ten requested report figures from verified artifacts/dataframes."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.edgecolor": "#17324d",
        "axes.labelcolor": "#17324d",
        "xtick.color": "#17324d",
        "ytick.color": "#17324d",
    })
    navy, blue, orange, green, gray = "#17324d", "#3178a8", "#e17c24", "#4d8b57", "#777777"
    paths = [figures_dir / name for name in FIGURE_NAMES]

    # 01: validation MAE, with the Hourly Mean 20% target reference.
    val_baselines = baseline_comparison.loc[baseline_comparison["split"] == "validation"]
    labels = [str(v) for v in val_baselines["reference_baseline"]] + ["Linear Regression", "Random Forest"]
    lr_mae = float(metrics.loc[(metrics.model_name == "Linear Regression") & (metrics.split == "validation") & (metrics.prediction_type == "clipped"), "mae"].iloc[0])
    rf_mae = float(metrics.loc[(metrics.model_name == "Random Forest") & (metrics.split == "validation") & (metrics.prediction_type == "clipped"), "mae"].iloc[0])
    values = val_baselines["reference_mae"].astype(float).tolist() + [lr_mae, rf_mae]
    hourly = float(val_baselines.loc[val_baselines.reference_baseline == "Hourly Mean", "reference_mae"].iloc[0])
    fig, ax = plt.subplots(figsize=(10, 5.8))
    bars = ax.bar(labels, values, color=[gray, blue, gray, orange, green])
    ax.axhline(hourly * 0.8, color=orange, linestyle="--", label="Mục tiêu: MAE thấp hơn Hourly Mean 20%")
    ax.set_ylabel("MAE (lượt thuê/giờ; thấp hơn tốt hơn)")
    ax.set_title("MAE validation — Baseline và mô hình")
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.tick_params(axis="x", rotation=15)
    ax.legend(loc="best")
    ax.grid(axis="y", alpha=0.2)
    _save_figure(fig, paths[0], "validation (3.478 quan sát)")

    # 02: three metric panels, clipped results only.
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2))
    for ax, metric, title in zip(axes, ("mae", "rmse", "r2"), ("MAE", "RMSE", "R²"), strict=True):
        x = np.arange(2)
        width = 0.34
        for offset, model, color in ((-width / 2, "Linear Regression", blue), (width / 2, "Random Forest", green)):
            rows = metrics.loc[(metrics.model_name == model) & (metrics.prediction_type == "clipped")].set_index("split")
            values_m = [float(rows.loc[split, metric]) for split in ("train", "validation")]
            bars = ax.bar(x + offset, values_m, width, label=model, color=color)
            ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
        ax.set_xticks(x, ["Train", "Validation"])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
        if metric == "r2":
            ax.axhline(0, color=gray, linewidth=0.8)
    axes[0].set_ylabel("Sai số (lượt thuê/giờ)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Train và validation — clipped metrics", color=navy)
    _save_figure(fig, paths[1], "train/validation; clipped")

    # 03: validation actual vs predicted.
    actual = validation_predictions["actual"].to_numpy(dtype=float)
    prediction = validation_predictions["clipped_prediction"].to_numpy(dtype=float)
    lim_low = float(min(actual.min(), prediction.min()))
    lim_high = float(max(actual.max(), prediction.max()))
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.scatter(actual, prediction, s=13, alpha=0.35, color=blue, edgecolors="none")
    ax.plot([lim_low, lim_high], [lim_low, lim_high], color=orange, linestyle="--", label="y = x")
    rf_val = metrics.loc[(metrics.model_name == "Random Forest") & (metrics.split == "validation") & (metrics.prediction_type == "clipped")].iloc[0]
    ax.text(0.03, 0.97, f"n={len(actual):,}\nMAE={rf_val.mae:.3f}\nRMSE={rf_val.rmse:.3f}\nR²={rf_val.r2:.3f}", transform=ax.transAxes, va="top", bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"})
    ax.set(xlim=(lim_low, lim_high), ylim=(lim_low, lim_high), xlabel="Actual cnt (lượt thuê/giờ)", ylabel="Random Forest clipped prediction (lượt thuê/giờ)", title="Actual và dự đoán — validation")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right")
    _save_figure(fig, paths[2], "validation (3.478 quan sát)")

    # 04: first seven calendar days; reindex creates NaN gaps, never zeros/interpolation.
    period_end = validation_start + pd.Timedelta(days=7)
    first_week = validation_predictions.loc[
        (validation_predictions.timestamp >= validation_start)
        & (validation_predictions.timestamp < period_end)
    ].set_index("timestamp")
    hourly_index = pd.date_range(validation_start, period_end - pd.Timedelta(hours=1), freq="h")
    week = first_week.reindex(hourly_index)
    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.plot(hourly_index, week["actual"], color=navy, linewidth=1.6, label="Actual")
    ax.plot(hourly_index, week["linear_regression_prediction"], color=orange, linewidth=1.2, label="Linear Regression")
    ax.plot(hourly_index, week["clipped_prediction"], color=green, linewidth=1.2, label="Random Forest")
    ax.plot(hourly_index, week["hourly_mean_prediction"], color=blue, linewidth=1.0, alpha=0.8, label="Hourly Mean")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    ax.set_ylabel("Lượt thuê/giờ")
    ax.set_title(f"Bảy ngày lịch đầu validation ({int(week['actual'].notna().sum())} giờ quan sát)")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2, fontsize=8)
    _save_figure(fig, paths[3], "bảy ngày lịch đầu validation; giờ thiếu để trống")

    # 05: top 20 transformed columns.
    top = importances.head(20).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(top["transformed_feature_name"], top["importance_pct"], color=blue)
    ax.set_xlabel("Impurity-based importance (%)")
    ax.set_title("Top 20 transformed feature importance")
    ax.text(0.01, -0.12, "Importance không phải feature importance nhân quả; chịu ảnh hưởng của mã hóa và đặc trưng tương quan.", transform=ax.transAxes, fontsize=8)
    ax.grid(axis="x", alpha=0.2)
    _save_figure(fig, paths[4], "Random Forest fit trên train; 116 transformed features")

    # 06: grouped to the 20 candidate features.
    grouped_plot = grouped_importances.sort_values("total_importance", ascending=True)
    colors = [blue if origin == "original" else green for origin in grouped_plot["feature_origin"]]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(grouped_plot["engineered_feature_name"], grouped_plot["importance_pct"], color=colors)
    ax.set_xlabel("Tổng impurity-based importance (%)")
    ax.set_title("Importance tổng hợp theo 20 đặc trưng ứng viên")
    ax.grid(axis="x", alpha=0.2)
    ax.text(0.01, -0.12, "Xanh dương: đặc trưng gốc; xanh lá: đặc trưng dẫn xuất. Không phải phân bổ về 11 biến gốc.", transform=ax.transAxes, fontsize=8)
    _save_figure(fig, paths[5], "train; grouped One-Hot outputs to candidate feature")

    # 07: residual distribution; compare LR descriptively.
    rf_residual = validation_predictions["actual"] - validation_predictions["clipped_prediction"]
    lr_residual = validation_predictions["actual"] - validation_predictions["linear_regression_prediction"]
    fig, ax = plt.subplots(figsize=(9, 5.8))
    ax.hist(rf_residual, bins=35, alpha=0.65, color=green, label="Random Forest")
    ax.hist(lr_residual, bins=35, alpha=0.45, color=orange, label="Linear Regression")
    ax.axvline(0, color=navy, linestyle="--", label="Residual = 0")
    ax.set_xlabel("Residual (actual − clipped prediction; lượt thuê/giờ)")
    ax.set_ylabel("Số quan sát")
    ax.set_title("Phân phối residual — validation")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    _save_figure(fig, paths[6], "validation; mô tả ban đầu")

    # 08: integer depth distribution.
    depths = tree_statistics["max_depth"].to_numpy(dtype=int)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    bins = np.arange(depths.min() - 0.5, depths.max() + 1.5, 1)
    ax.hist(depths, bins=bins, color=blue, edgecolor="white")
    ax.set_xlabel("Max depth mỗi cây")
    ax.set_ylabel("Số cây")
    ax.set_title(f"Độ sâu của {len(depths)} cây (min={depths.min()}, mean={depths.mean():.2f}, max={depths.max()})")
    ax.set_xticks(np.arange(depths.min(), depths.max() + 1, max(1, int((depths.max() - depths.min()) / 8))))
    ax.grid(axis="y", alpha=0.2)
    _save_figure(fig, paths[7], "cấu trúc cây fit trên train")

    # 09: node/leaf complexity, no threshold claim.
    fig, ax = plt.subplots(figsize=(8, 5.8))
    points = ax.scatter(tree_statistics["node_count"], tree_statistics["leaf_count"], c=tree_statistics["max_depth"], cmap="viridis", alpha=0.8)
    fig.colorbar(points, ax=ax, label="Max depth")
    ax.set_xlabel("Node count")
    ax.set_ylabel("Leaf count")
    ax.set_title("Node và leaf count theo từng cây")
    ax.grid(alpha=0.2)
    _save_figure(fig, paths[8], "cấu trúc 100 cây fit trên train")

    # 10: raw vs clipped, separate metric panels.
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.2))
    for ax, metric, title in zip(axes, ("mae", "rmse", "r2"), ("MAE", "RMSE", "R²"), strict=True):
        positions = np.arange(2)
        width = 0.34
        for offset, prediction_type, color in ((-width / 2, "raw", orange), (width / 2, "clipped", green)):
            values_m = []
            for split in ("train", "validation"):
                row = metrics.loc[(metrics.model_name == "Random Forest") & (metrics.split == split) & (metrics.prediction_type == prediction_type)]
                values_m.append(float(row.iloc[0][metric]))
            bars = ax.bar(positions + offset, values_m, width, color=color, label=prediction_type)
            ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
        ax.set_xticks(positions, ["Train", "Validation"])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
        if metric == "r2": ax.axhline(0, color=gray, linewidth=0.8)
    axes[0].legend(title="Prediction")
    fig.suptitle("Raw và clipped metrics — clipping có thể không đổi dự đoán")
    _save_figure(fig, paths[9], "train/validation")
    return paths


def _assert_metric_close(actual: float, expected: float, label: str) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Tái dựng không khớp {label}: {actual} != {expected}.")


def _build_observation_rows(
    metrics: pd.DataFrame,
    baseline_comparison: pd.DataFrame,
    linear_comparison: pd.DataFrame,
    diagnostics: pd.DataFrame,
    importances: pd.DataFrame,
    grouped_importances: pd.DataFrame,
    tree_statistics: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Create evidence and questions only; leave student interpretation blank."""
    def metric(model: str, split: str, name: str) -> float:
        row = metrics.loc[(metrics.model_name == model) & (metrics.split == split) & (metrics.prediction_type == "clipped")]
        return float(row.iloc[0][name])

    val_rf_mae = metric("Random Forest", "validation", "mae")
    hourly = baseline_comparison.loc[(baseline_comparison.split == "validation") & (baseline_comparison.reference_baseline == "Hourly Mean")].iloc[0]
    lr = linear_comparison.loc[linear_comparison.split == "validation"].iloc[0]
    target_mae = float(hourly.reference_mae) * 0.8
    top_transformed = importances.head(3)
    top_grouped = grouped_importances.head(3)
    val_diag = diagnostics.loc[diagnostics.split == "validation"].iloc[0]
    residual = predictions["actual"] - predictions["clipped_prediction"]
    rows = [
        ("RF-O01", "Global Mean", "Compare RF with Global Mean on validation.", "Validation clipped MAE={:.6f}; Global Mean MAE={:.6f}; improvement={:.6f}%".format(val_rf_mae, float(baseline_comparison.loc[(baseline_comparison.split == "validation") & (baseline_comparison.reference_baseline == "Global Mean"), "reference_mae"].iloc[0]), float(baseline_comparison.loc[(baseline_comparison.split == "validation") & (baseline_comparison.reference_baseline == "Global Mean"), "improvement_pct"].iloc[0])), "random_forest_baseline_comparison.csv", "validation", "So sánh cùng split; chưa đánh giá test."),
        ("RF-O02", "Hourly Mean", "Hourly Mean khác RF ra sao trên validation?", f"RF MAE={val_rf_mae:.6f}; Hourly Mean MAE={float(hourly.reference_mae):.6f}; improvement={float(hourly.improvement_pct):.6f}%", "random_forest_baseline_comparison.csv", "validation", "Improvement là giảm MAE tương đối."),
        ("RF-O03", "Hour × Workingday Mean", "So sánh RF với baseline ghép giờ/ngày làm việc.", f"RF MAE={val_rf_mae:.6f}; Hour × Workingday MAE={float(baseline_comparison.loc[(baseline_comparison.split == 'validation') & (baseline_comparison.reference_baseline == 'Hour × Workingday Mean'), 'reference_mae'].iloc[0]):.6f}", "random_forest_baseline_comparison.csv", "validation", "Chỉ là so sánh baseline trên cùng validation."),
        ("RF-O04", "Mục tiêu MAE 20%", "Mức MAE validation có thấp hơn ngưỡng mục tiêu không?", f"Ngưỡng={target_mae:.6f}; RF clipped MAE={val_rf_mae:.6f}; đạt={val_rf_mae <= target_mae}", "random_forest_training_report.json", "validation", "Mục tiêu tham chiếu, không phải chọn mô hình cuối."),
        ("RF-O05", "Linear Regression", "RF và Linear Regression khác nhau thế nào cùng split?", f"RF MAE={val_rf_mae:.6f}; Linear MAE={float(lr.linear_mae):.6f}; RF MAE improvement={float(lr.mae_improvement_pct_vs_linear):.6f}%", "random_forest_linear_comparison.csv", "validation", "Cùng schema ứng viên và ranh giới; lần thử ban đầu."),
        ("RF-O06", "RMSE và sai số lớn", "RMSE so với MAE gợi ý câu hỏi nào về sai số lớn?", f"RF validation MAE={val_rf_mae:.6f}; RMSE={metric('Random Forest','validation','rmse'):.6f}", "random_forest_metrics.csv", "validation", "Không tự xác định các trường hợp lỗi lớn từ hai metric tổng hợp."),
        ("RF-O07", "R² validation", "R² validation biểu thị điều gì trong thiết kế hiện tại?", f"RF validation R²={metric('Random Forest','validation','r2'):.6f}", "random_forest_metrics.csv", "validation", "R² không chứng minh nhân quả hay khả năng vận hành ngoài miền."),
        ("RF-O08", "Generalization gap", "Khoảng cách train–validation có thể do yếu tố nào?", f"MAE gap={metric('Random Forest','validation','mae')-metric('Random Forest','train','mae'):.6f}; RMSE gap={metric('Random Forest','validation','rmse')-metric('Random Forest','train','rmse'):.6f}; R² gap={metric('Random Forest','train','r2')-metric('Random Forest','validation','r2'):.6f}", "random_forest_generalization_comparison.csv", "train/validation", "Không có ngưỡng tự đặt để kết luận overfitting."),
        ("RF-O09", "Validation/train MAE", "Tỷ lệ validation/train MAE cần được diễn giải thế nào?", f"Ratio={float(metric('Random Forest','validation','mae')/metric('Random Forest','train','mae')):.6f}", "random_forest_generalization_comparison.csv", "train/validation", "Khác biệt split và ngoại suy theo thời gian cũng có thể tác động."),
        ("RF-O10", "Clipping", "Clipping có làm thay đổi prediction trong lần thử không?", f"negative_count train={int(diagnostics.loc[diagnostics.split=='train','negative_prediction_count'].iloc[0])}; validation={int(val_diag.negative_prediction_count)}; changed validation={int(val_diag.changed_prediction_count)}", "random_forest_prediction_diagnostics.csv", "train/validation", "Không có đổi prediction thì raw/clipped metrics bằng nhau."),
        ("RF-O11", "Top transformed importance", "Các transformed output đứng đầu có thể bị ảnh hưởng bởi cách mã hóa ra sao?", "; ".join(f"{r.transformed_feature_name}={r.importance_pct:.4f}%" for r in top_transformed.itertuples()), "random_forest_feature_importances.csv", "train-fit estimator", "Impurity-based importance có thiên lệch; correlated outputs có thể chia importance."),
        ("RF-O12", "Grouped importance", "Tổng hợp One-Hot về candidate feature thay đổi cách đọc ra sao?", "; ".join(f"{r.engineered_feature_name}={r.importance_pct:.4f}%" for r in top_grouped.itertuples()), "random_forest_grouped_feature_importances.csv", "train-fit estimator", "Không phân bổ importance về các biến gốc và không suy luận nhân quả."),
        ("RF-O13", "Độ sâu cây", "Phân phối độ sâu cho biết gì và không cho biết gì?", f"min={int(tree_statistics.max_depth.min())}; mean={tree_statistics.max_depth.mean():.4f}; max={int(tree_statistics.max_depth.max())}; trees={len(tree_statistics)}", "random_forest_tree_statistics.csv", "train-fit estimator", "Depth đơn lẻ không đủ kết luận overfitting."),
        ("RF-O14", "Residual", "Residual plot có thể gợi ra nhóm sai số nào cần nhóm khảo sát tiếp?", f"Validation residual min={residual.min():.6f}; max={residual.max():.6f}; n={len(residual)}", "random_forest_validation_predictions.csv", "validation", "Mô tả ban đầu; chưa phải phân tích lỗi chuyên sâu."),
        ("RF-O15", "Giới hạn", "Weather availability, giai đoạn dữ liệu và thiết kế thời gian giới hạn kết luận ra sao?", f"Data: Washington D.C. 2011–2012; test_evaluated=false; CV/tuning chưa thực hiện.", "random_forest_report.json", "research design", "Weather lịch sử không đồng nghĩa dự báo tương lai; peak windows được lựa chọn từ toàn train trước CV."),
    ]
    generated = pd.DataFrame(rows, columns=["observation_id", "topic", "research_question", "evidence", "evidence_source", "split", "interpretation_caution"])
    return merge_student_observations(generated)


def _validate_original_random_forest_artifacts() -> tuple[
    dict[str, Any],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, str],
]:
    """Load and structurally validate the seven original 6C.2 artifacts."""
    paths = [OUTPUT_DIR / name for name in PROTECTED_RF_ARTIFACT_NAMES]
    missing = [path.name for path in paths if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f"Thiếu hoặc rỗng artifact 6C.2: {missing}")
    training_report = json.loads(paths[6].read_text(encoding="utf-8"), parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)))
    metrics = pd.read_csv(paths[0])
    baseline_comparison = pd.read_csv(paths[1])
    linear_comparison = pd.read_csv(paths[2])
    predictions = pd.read_csv(paths[3], parse_dates=["timestamp"])
    diagnostics = pd.read_csv(paths[4])
    training_diagnostics = pd.read_csv(paths[5])
    if len(metrics) != 4 or set(metrics["split"]) != {"train", "validation"} or set(metrics["prediction_type"]) != {"raw", "clipped"}:
        raise ValueError("RF metrics artifact cần đúng 4 dòng train/validation raw/clipped.")
    if len(baseline_comparison) != 6 or len(linear_comparison) != 2:
        raise ValueError("Số dòng baseline/Linear comparison không đúng.")
    if len(predictions) != EXPECTED_COUNTS["validation"] or predictions["timestamp"].duplicated().any():
        raise ValueError("Validation prediction artifact sai số dòng hoặc timestamp trùng.")
    if len(diagnostics) != 2 or len(training_diagnostics) != 1:
        raise ValueError("Prediction/training diagnostics sai số dòng.")
    if training_report.get("technical_validation", {}).get("test_evaluated") is not False:
        raise ValueError("Training report không xác nhận test chưa đánh giá.")
    if training_report.get("student_review", {}).get("academic_acceptance") is not False:
        raise ValueError("Academic acceptance phải giữ false.")
    numeric = metrics.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise ValueError("Metrics artifact chứa giá trị không hữu hạn.")
    return training_report, metrics, baseline_comparison, linear_comparison, predictions, diagnostics, training_diagnostics


def run_random_forest_report_reconstruction() -> dict[str, Any]:
    """Re-fit once on train only, verify against original results, then report.

    This reconstruction is solely to recover the in-memory fitted estimator for
    importance/tree diagnostics. It never overwrites the seven 6C.2 artifacts.
    """
    original_hashes = {name: _sha256(OUTPUT_DIR / name) for name in PROTECTED_RF_ARTIFACT_NAMES}
    original_report, original_metrics, baseline_comparison, linear_comparison, original_predictions, diagnostics, original_training_diagnostics = _validate_original_random_forest_artifacts()

    current_dataset_hash = _sha256(CLEANED_HOUR_DATA_PATH)
    expected_dataset_hash = str(original_report["dataset"]["sha256"]).upper()
    if current_dataset_hash != expected_dataset_hash:
        raise ValueError("Cleaned dataset fingerprint khác training report gốc; dừng tái dựng.")
    boundaries = load_temporal_boundaries(EDA_SCOPE_PATH)
    for split_name, boundary in boundaries.items():
        recorded = original_report["temporal_boundaries"][split_name]
        if int(recorded["row_count"]) != int(boundary["row_count"]):
            raise ValueError(f"Số dòng {split_name} khác training report gốc.")
        if pd.Timestamp(recorded["start_timestamp"]) != boundary["start_timestamp"]:
            raise ValueError(f"Mốc bắt đầu {split_name} khác training report gốc.")
        if pd.Timestamp(recorded["end_timestamp"]) != boundary["end_timestamp"]:
            raise ValueError(f"Mốc kết thúc {split_name} khác training report gốc.")
    feature_schema = json.loads(FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
    engineered_schema = json.loads(ENGINEERED_FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
    raw_features = list(FEATURE_ORDER)
    if feature_schema.get("raw_feature_columns") != raw_features:
        raise ValueError("Raw schema khác artifact ban đầu.")
    if engineered_schema.get("all_feature_columns") != original_report.get("engineered_feature_columns"):
        raise ValueError("Engineered schema khác feature schema trong báo cáo training.")
    if original_report.get("model_configuration") != DEFAULT_RANDOM_FOREST_PARAMS:
        raise ValueError("Cấu hình model khác cấu hình factory hiện tại.")
    if original_report.get("environment", {}).get("scikit_learn") != sklearn.__version__:
        raise ValueError("scikit-learn version khác lần fit ban đầu; không tái dựng để so sánh.")
    if original_report.get("prediction_policy", "") == "" and original_report.get("clipping_policy", "") == "":
        raise ValueError("Training report thiếu prediction policy.")

    cleaned = load_cleaned_data(CLEANED_HOUR_DATA_PATH)
    timestamp = cleaned["timestamp"]
    masks = {
        name: timestamp.between(region["start_timestamp"], region["end_timestamp"], inclusive="both")
        for name, region in boundaries.items()
    }
    assigned = sum(mask.astype(np.int8) for mask in masks.values())
    if not assigned.eq(1).all():
        raise ValueError("Temporal boundaries không gán duy nhất mỗi row.")
    expected = {"train": 10437, "validation": 3478, "test": 3464}
    if {name: int(mask.sum()) for name, mask in masks.items()} != expected:
        raise ValueError("Số dòng split khác phạm vi đã nghiệm thu.")
    train = cleaned.loc[masks["train"]].copy(deep=True)
    validation = cleaned.loc[masks["validation"]].copy(deep=True)
    X_train = train.loc[:, raw_features].copy(deep=True)
    y_train = train.loc[:, "cnt"].copy(deep=True)
    X_validation = validation.loc[:, raw_features].copy(deep=True)
    y_validation = validation.loc[:, "cnt"].copy(deep=True)
    # Do not materialize test rows/target; only their timestamps/count were covered above.
    if not X_train.index.equals(y_train.index) or not X_validation.index.equals(y_validation.index):
        raise ValueError("Tái dựng có X/y index không thẳng hàng.")

    fit_started = time.perf_counter()
    pipeline = fit_random_forest(X_train, y_train)
    reconstruction_fit_seconds = time.perf_counter() - fit_started
    train_pred = predict_random_forest_with_diagnostics(pipeline, X_train)
    validation_pred = predict_random_forest_with_diagnostics(pipeline, X_validation)
    train_eval = evaluate_random_forest(y_train, train_pred["raw_prediction"], train_pred["clipped_prediction"], split="train")
    validation_eval = evaluate_random_forest(y_validation, validation_pred["raw_prediction"], validation_pred["clipped_prediction"], split="validation")

    reconstructed_metrics = []
    for evaluation in (train_eval, validation_eval):
        for prediction_type in ("raw", "clipped"):
            reconstructed_metrics.append({
                "split": evaluation["split"],
                "prediction_type": prediction_type,
                "n_samples": evaluation["n_samples"],
                **evaluation[f"{prediction_type}_metrics"],
            })
    reconstructed_metrics_frame = pd.DataFrame(reconstructed_metrics)
    for _, row in original_metrics.iterrows():
        matching = reconstructed_metrics_frame.loc[
            (reconstructed_metrics_frame.split == row.split)
            & (reconstructed_metrics_frame.prediction_type == row.prediction_type)
        ]
        if len(matching) != 1:
            raise ValueError("Metrics tái dựng không khớp schema artifact gốc.")
        rebuilt = matching.iloc[0]
        for column in ("n_samples", "mae", "rmse", "r2"):
            _assert_metric_close(float(rebuilt[column]), float(row[column]), f"{row.split}/{row.prediction_type}/{column}")

    saved_raw = original_predictions["raw_prediction"].to_numpy(dtype=np.float64)
    rebuilt_raw = validation_pred["raw_prediction"].to_numpy(dtype=np.float64)
    if not original_predictions["timestamp"].equals(validation["timestamp"].reset_index(drop=True)):
        raise ValueError("Tái dựng validation timestamps không khớp artifact gốc.")
    if not np.array_equal(original_predictions["actual"].to_numpy(), validation["cnt"].reset_index(drop=True).to_numpy()):
        raise ValueError("Tái dựng validation actual không khớp artifact gốc.")
    if not np.allclose(saved_raw, rebuilt_raw, rtol=1e-10, atol=1e-10):
        max_diff = float(np.max(np.abs(saved_raw - rebuilt_raw)))
        raise ValueError(f"Raw validation prediction tái dựng không khớp; max abs diff={max_diff}.")
    if not np.allclose(original_predictions["clipped_prediction"].to_numpy(dtype=float), validation_pred["clipped_prediction"].to_numpy(dtype=float), rtol=1e-10, atol=1e-10):
        raise ValueError("Clipped validation prediction tái dựng không khớp artifact gốc.")

    estimator = pipeline.named_steps["regressor"]
    fitted_preprocessing = pipeline.named_steps["preprocessing"]
    column_transformer = fitted_preprocessing.named_steps["column_transformer"]
    names = [str(name) for name in column_transformer.get_feature_names_out()]
    detailed_importances, grouped_importances = build_feature_importance_frames(
        names,
        np.asarray(estimator.feature_importances_, dtype=np.float64),
        engineered_schema,
        raw_features,
    )
    tree_statistics = build_tree_statistics(estimator)
    if len(tree_statistics) != int(estimator.n_estimators):
        raise ValueError("Tree statistics không có đúng số estimator fitted.")
    generalization_metrics = pd.concat([
        reconstructed_metrics_frame.assign(model_name="Random Forest"),
        pd.read_csv(LINEAR_METRICS_PATH).assign(model_name="Linear Regression"),
    ], ignore_index=True, sort=False)
    generalization = build_generalization_comparison(generalization_metrics)
    prediction_frame = original_predictions.copy(deep=True)
    baseline_predictions = pd.read_csv(BASELINE_VALIDATION_PREDICTIONS_PATH, parse_dates=["timestamp"])
    linear_predictions = pd.read_csv(LINEAR_VALIDATION_PATH, parse_dates=["timestamp"])
    for frame, label in ((baseline_predictions, "Baseline"), (linear_predictions, "Linear Regression")):
        if not frame["timestamp"].equals(prediction_frame["timestamp"]):
            raise ValueError(f"Timestamp validation không khớp {label}.")
        actual_column = "actual_cnt"
        if not np.array_equal(frame[actual_column].to_numpy(), prediction_frame["actual"].to_numpy()):
            raise ValueError(f"Actual validation không khớp {label}.")

    metric_plot_frame = pd.concat([
        reconstructed_metrics_frame.assign(model_name="Random Forest"),
        pd.read_csv(LINEAR_METRICS_PATH).assign(model_name="Linear Regression"),
    ], ignore_index=True, sort=False)
    report_group = original_report.get("group_decisions", {})
    report = {
        "project": "BikeSharingForecast",
        "model": "RandomForestRegressor",
        "initial_experiment": True,
        "source_training_report": TRAINING_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "dataset_fingerprint": {"algorithm": "SHA-256", "path": CLEANED_HOUR_DATA_PATH.relative_to(PROJECT_ROOT).as_posix(), "sha256": current_dataset_hash},
        "temporal_split": original_report["temporal_boundaries"],
        "feature_schema": {"raw_features": raw_features, "engineered_features": engineered_schema["all_feature_columns"], "transformed_feature_count": len(names)},
        "model_configuration": DEFAULT_RANDOM_FOREST_PARAMS,
        "training_metrics": original_metrics.to_dict(orient="records"),
        "validation_metrics_recalculated": {
            kind: {key: float(value) for key, value in evaluate_random_forest(y_validation, validation_pred["raw_prediction"], validation_pred["clipped_prediction"], split="validation")[f"{kind}_metrics"].items() if key in {"mae", "rmse", "r2"}}
            for kind in ("raw", "clipped")
        },
        "baseline_comparison": baseline_comparison.to_dict(orient="records"),
        "linear_regression_comparison": linear_comparison.to_dict(orient="records"),
        "generalization_comparison": generalization.to_dict(orient="records"),
        "reconstruction_verification": {
            "reason": "Không lưu estimator ở 6C.2; cần fitted estimator để trích impurity importance và tree structure.",
            "fit_count": 1,
            "fit_scope": "train only",
            "reconstruction_fit_time_seconds": reconstruction_fit_seconds,
            "original_fit_time_seconds_preserved": float(original_training_diagnostics.iloc[0]["fit_time_seconds"]),
            "validation_raw_predictions_match": True,
            "validation_clipped_predictions_match": True,
            "train_validation_metrics_match_original_csv": True,
            "max_abs_validation_raw_prediction_difference": float(np.max(np.abs(saved_raw - rebuilt_raw))),
            "comparison_tolerance": {"rtol": 1e-10, "atol": 1e-10},
        },
        "feature_importance": {
            "method": "RandomForestRegressor impurity-based feature_importances_",
            "count": len(detailed_importances),
            "sum": float(detailed_importances["importance"].sum()),
            "top10_transformed": detailed_importances.head(10).to_dict(orient="records"),
            "limitations": [
                "Impurity importance may favor features with many possible split points.",
                "Correlated features may share or mask importance.",
                "Aggregating One-Hot outputs does not remove those biases.",
                "Importance is not causal evidence and low importance alone does not make a feature useless.",
                "Permutation importance and feature selection were not performed.",
            ],
        },
        "grouped_feature_importance": {"candidate_count": len(grouped_importances), "sum": float(grouped_importances["total_importance"].sum()), "top10": grouped_importances.head(10).to_dict(orient="records"), "interpretation_scope": "sum of transformed outputs to each of the 20 candidate features only"},
        "tree_statistics": {
            "tree_count": len(tree_statistics),
            "max_depth_min": int(tree_statistics.max_depth.min()),
            "max_depth_mean": float(tree_statistics.max_depth.mean()),
            "max_depth_max": int(tree_statistics.max_depth.max()),
            "node_count_min": int(tree_statistics.node_count.min()),
            "node_count_mean": float(tree_statistics.node_count.mean()),
            "node_count_max": int(tree_statistics.node_count.max()),
            "leaf_count_min": int(tree_statistics.leaf_count.min()),
            "leaf_count_mean": float(tree_statistics.leaf_count.mean()),
            "leaf_count_max": int(tree_statistics.leaf_count.max()),
        },
        "prediction_diagnostics": pd.read_csv(OUTPUT_DIR / "random_forest_prediction_diagnostics.csv").to_dict(orient="records"),
        "figures": [path.relative_to(PROJECT_ROOT).as_posix() for path in (FIGURES_DIR / name for name in FIGURE_NAMES)],
        "known_limitations": [
            "Initial experiment only; no final model choice.",
            "No test evaluation, cross-validation, tuning, or feature selection.",
            "Six evidence-changed decisions still need group review; old numeric evidence snapshots are unavailable.",
            "Peak-hour rules were chosen from the full training target before future temporal CV; fold-level selection bias is possible.",
            "Impurity importance is biased/conditional and not causal; no permutation importance was run.",
            "Historical weather observations may not be available at a future forecast origin without external weather forecasts.",
            "The dataset covers Washington D.C. in 2011–2012; it does not establish transportability to other cities or current years.",
        ],
        "student_review": {
            "academic_acceptance": False,
            "initial_rf_schema_confirmation": report_group.get("schema_for_this_initial_random_forest_experiment"),
            "feature_register_modified": False,
            "student_interpretations": "group to complete",
        },
        "pending_student_decisions": [
            "Complete the group's review of the 20 candidate features, including six evidence-changed items whose earlier numeric snapshots are unavailable.",
            "Write and review the 15 research observations; student_observation fields remain blank until the group supplies them.",
            "Interpret impurity-based importance with its documented bias and correlation limitations; do not treat it as causal evidence or automatic feature selection.",
            "Complete academic review; this initial experiment does not select a final model or feature schema.",
        ],
        "academic_review_status": {
            "academic_acceptance": False,
            "student_interpretations_complete": False,
            "feature_decision_register_modified": False,
        },
        "test_evaluated": False,
        "tuning_completed": False,
        "cross_validation_completed": False,
        "model_exported": False,
    }

    baseline_comparison_original = baseline_comparison.copy(deep=True)
    linear_comparison_original = linear_comparison.copy(deep=True)
    diagnostic_input = diagnostics.copy(deep=True)
    # Plot inputs come from the verified CSV/report artifacts and the reconstructed predictions.
    figure_paths = create_random_forest_figures(
        metrics=metric_plot_frame,
        baseline_comparison=baseline_comparison_original,
        validation_predictions=prediction_frame,
        importances=detailed_importances,
        grouped_importances=grouped_importances,
        tree_statistics=tree_statistics,
        figures_dir=FIGURES_DIR,
        validation_start=boundaries["validation"]["start_timestamp"],
        diagnostics=diagnostic_input,
    )
    observations = _build_observation_rows(
        metric_plot_frame, baseline_comparison_original, linear_comparison_original,
        diagnostic_input, detailed_importances, grouped_importances,
        tree_statistics, prediction_frame,
    )

    # Validate generated figure bytes/DPI before writing report or observations.
    from PIL import Image

    figure_checks = []
    for path in figure_paths:
        with Image.open(path) as image_file:
            dpi = image_file.info.get("dpi")
            if image_file.format != "PNG" or image_file.width < 800 or image_file.height < 500:
                raise ValueError(f"Biểu đồ không hợp lệ về định dạng/kích thước: {path.name}")
            if dpi and not all(math.isclose(float(value), 300.0, abs_tol=1.0) for value in dpi[:2]):
                raise ValueError(f"DPI khác 300: {path.name} ({dpi})")
            figure_checks.append({"path": path.relative_to(PROJECT_ROOT).as_posix(), "width_px": image_file.width, "height_px": image_file.height, "dpi": dpi})

    detailed_importances.to_csv(FEATURE_IMPORTANCES_PATH, index=False, encoding="utf-8")
    grouped_importances.to_csv(GROUPED_IMPORTANCES_PATH, index=False, encoding="utf-8")
    tree_statistics.to_csv(TREE_STATISTICS_PATH, index=False, encoding="utf-8")
    generalization.to_csv(GENERALIZATION_PATH, index=False, encoding="utf-8")
    observations.to_csv(OBSERVATIONS_PATH, index=False, encoding="utf-8")
    report["figure_checks"] = figure_checks
    report["artifacts"] = [
        FEATURE_IMPORTANCES_PATH.relative_to(PROJECT_ROOT).as_posix(),
        GROUPED_IMPORTANCES_PATH.relative_to(PROJECT_ROOT).as_posix(),
        TREE_STATISTICS_PATH.relative_to(PROJECT_ROOT).as_posix(),
        GENERALIZATION_PATH.relative_to(PROJECT_ROOT).as_posix(),
        OBSERVATIONS_PATH.relative_to(PROJECT_ROOT).as_posix(),
        REPORT_PATH.relative_to(PROJECT_ROOT).as_posix(),
        *[path.relative_to(PROJECT_ROOT).as_posix() for path in figure_paths],
    ]
    _write_json(REPORT_PATH, report)

    current_original_hashes = {name: _sha256(OUTPUT_DIR / name) for name in PROTECTED_RF_ARTIFACT_NAMES}
    if original_hashes != current_original_hashes:
        raise RuntimeError("Một trong bảy artifact huấn luyện gốc đã bị thay đổi khi tạo báo cáo.")
    return report


def main(argv: list[str] | None = None) -> None:
    """Build the reporting bundle only when explicitly requested."""
    parser = argparse.ArgumentParser(description="Random Forest reporting")
    parser.add_argument("--build-report", action="store_true", help="Reconstruct once on train, verify, and create report artifacts.")
    args = parser.parse_args(argv)
    if not args.build_report:
        raise SystemExit("Use --build-report to rebuild and verify the fitted estimator on train.")
    report = run_random_forest_report_reconstruction()
    print("Random Forest report built from one train-only reconstruction; original training artifacts were retained.")
    print(f"Features: transformed={report['feature_importance']['count']}, grouped={report['grouped_feature_importance']['candidate_count']}")
    print(f"Figures: {len(report['figures'])}; report: {REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()

