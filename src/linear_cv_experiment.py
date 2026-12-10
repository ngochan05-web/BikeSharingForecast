"""Run the confirmed retrospective Linear Regression temporal CV experiment.

The default entry point is read-only. ``--run-cv`` is the only path that loads
the confirmed outer-train rows and performs the five fold-local fits. Test and
outer-validation rows are never loaded by this module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CLEANED_HOUR_DATA_PATH, PROJECT_ROOT
from src.cv_feature_engineering import (
    CV_CANDIDATE_FEATURES,
    CV_CATEGORICAL_FEATURES,
    CV_DERIVED_FEATURES,
    CV_NUMERICAL_FEATURES,
    CV_RAW_FEATURES,
)
from src.data_splitting import load_temporal_boundaries, validate_cleaned_input
from src.linear_regression_cv import (
    evaluate_linear_regression_cv_fold,
    fit_linear_regression_cv,
    predict_linear_regression_cv_with_diagnostics,
    validate_cv_research_handoff,
)
from src.metrics import calculate_mae_improvement, calculate_regression_metrics

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cross_validation" / "linear_regression"
MEMBERSHIP_PATH = PROJECT_ROOT / "outputs" / "cross_validation" / "temporal_cv_membership.csv"
FOLD_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "cross_validation" / "temporal_cv_fold_summary.csv"
BASELINE_OOF_PATH = PROJECT_ROOT / "outputs" / "cross_validation" / "baselines" / "baseline_cv_oof_predictions.csv"
BASELINE_FOLD_METRICS_PATH = PROJECT_ROOT / "outputs" / "cross_validation" / "baselines" / "baseline_cv_fold_metrics.csv"
BASELINE_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "cross_validation" / "baselines" / "baseline_cv_summary_metrics.csv"
REFERENCE_TARGETS_PATH = PROJECT_ROOT / "outputs" / "cross_validation" / "baselines" / "baseline_cv_reference_targets.csv"
BASELINE_REPORT_PATH = PROJECT_ROOT / "outputs" / "cross_validation" / "baselines" / "baseline_cv_report.json"
CONFIRMED_HANDOFF_PATH = PROJECT_ROOT / "outputs" / "cross_validation" / "pipeline" / "step7c2_handoff.json"
FEATURE_SCHEMA_PATH = PROJECT_ROOT / "outputs" / "cross_validation" / "cv_feature_schema_confirmed.json"
CONTRACT_PATH = PROJECT_ROOT / "outputs" / "cross_validation" / "temporal_cv_contract_confirmed.json"
BASELINE_METHODS = {
    "global_mean": "global_mean_prediction",
    "hourly_mean": "hourly_mean_prediction",
    "hour_workingday_mean": "hour_workingday_mean_prediction",
}
CSV_ARTIFACTS = (
    "linear_cv_fold_metrics.csv",
    "linear_cv_summary_metrics.csv",
    "linear_cv_oof_predictions.csv",
    "linear_cv_prediction_diagnostics.csv",
    "linear_cv_preprocessing_diagnostics.csv",
    "linear_cv_encoder_categories.csv",
    "linear_cv_unknown_category_diagnostics.csv",
    "linear_cv_scaler_statistics.csv",
    "linear_cv_transformed_feature_names.csv",
    "linear_cv_baseline_comparison.csv",
    "linear_cv_target_assessment.csv",
    "linear_cv_coefficients.csv",
    "linear_cv_training_diagnostics.csv",
    "linear_cv_integrity_checks.csv",
)


def _strict_load(path: Path) -> dict[str, Any]:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=lambda token: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant: {token}")),
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _append_execution_attempt(path: Path, attempt: dict[str, Any]) -> None:
    if path.exists():
        payload = _strict_load(path)
        attempts = payload.get("attempts", [])
    else:
        attempts = []
    _write_json(path, {"experiment": "Linear Regression temporal CV", "attempts": [*attempts, attempt]})


def _update_execution_attempt(path: Path, attempt: dict[str, Any]) -> None:
    payload = _strict_load(path)
    attempts = payload["attempts"]
    for index in range(len(attempts) - 1, -1, -1):
        if attempts[index]["attempt_id"] == attempt["attempt_id"]:
            attempts[index] = attempt
            break
    _write_json(path, payload)


def _refresh_execution_summary(path: Path) -> dict[str, Any]:
    """Record cumulative versus successful-attempt work without losing retries."""
    payload = _strict_load(path)
    attempts = payload.get("attempts", [])
    summary = {
        "attempt_count": len(attempts),
        "completed_attempt_count": sum(item.get("status") == "completed" for item in attempts),
        "failed_attempt_count": sum(item.get("status") == "failed" for item in attempts),
        "cumulative_fit_calls": sum(int(item.get("fit_calls", 0)) for item in attempts),
        "cumulative_predict_calls": sum(int(item.get("predict_calls", 0)) for item in attempts),
        "successful_attempt_fit_calls": sum(int(item.get("fit_calls", 0)) for item in attempts if item.get("status") == "completed"),
        "successful_attempt_predict_calls": sum(int(item.get("predict_calls", 0)) for item in attempts if item.get("status") == "completed"),
    }
    payload["attempt_summary"] = summary
    _write_json(path, payload)
    return summary


def run_preflight() -> dict[str, Any]:
    """Check metadata/contracts and the dataset fingerprint without loading rows."""
    handoff = _strict_load(CONFIRMED_HANDOFF_PATH)
    schema = _strict_load(FEATURE_SCHEMA_PATH)
    contract = _strict_load(CONTRACT_PATH)
    verified = validate_cv_research_handoff()
    if handoff.get("ready_for_retrospective_linear_cv") is not True:
        raise ValueError("Handoff 7C.1 has not declared retrospective Linear Regression CV ready.")
    if handoff.get("ready_for_operational_forecast") is not False:
        raise ValueError("Operational readiness flag is inconsistent with the confirmed limitations.")
    if handoff.get("baseline_cv_completed") is not True:
        raise ValueError("Step 7B Baseline CV is not marked complete in the 7C.1 handoff.")
    if handoff.get("academic_acceptance") is not False:
        raise ValueError("Academic acceptance must remain false.")
    if contract.get("cv_policy_confirmed") is not True or contract.get("gap_hours") != 0:
        raise ValueError("Confirmed temporal policy/gap is missing or inconsistent.")
    if contract.get("fold_count") != 5 or schema.get("candidate_features") != list(CV_CANDIDATE_FEATURES):
        raise ValueError("Confirmed fold count or 18-feature schema is inconsistent.")
    if handoff.get("dataset_fingerprint_sha256") != verified["dataset_fingerprint_sha256"]:
        raise ValueError("Dataset fingerprint differs between the confirmed handoff and contract.")
    actual_fingerprint = hashlib.sha256(CLEANED_HOUR_DATA_PATH.read_bytes()).hexdigest()
    if actual_fingerprint.lower() != verified["dataset_fingerprint_sha256"].lower():
        raise ValueError("Processed dataset fingerprint mismatch; stopped before fitting.")
    baseline_report = _strict_load(BASELINE_REPORT_PATH)
    if baseline_report.get("baseline_cv_completed") is not True:
        raise ValueError("Baseline CV report does not confirm completion.")
    if baseline_report.get("outer_validation_or_test_targets_loaded") is not False:
        raise ValueError("Baseline CV target isolation status is inconsistent.")
    return {
        "status": "PASS",
        "dataset_fingerprint_sha256": actual_fingerprint,
        "temporal_boundaries": verified["temporal_boundaries"],
        "fold_count": verified["fold_count"],
        "gap_hours": verified["gap_hours"],
        "feature_count": len(CV_CANDIDATE_FEATURES),
        "baseline_cv_completed": True,
        "ready_for_retrospective_linear_cv": True,
        "ready_for_operational_forecast": False,
        "academic_acceptance": False,
        "dataset_rows_loaded": 0,
    }


def load_outer_train_only() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load only the first, confirmed outer-train rows from the cleaned CSV."""
    boundaries = load_temporal_boundaries()
    train_boundary = boundaries["train"]
    expected_rows = int(train_boundary["row_count"])
    frame = pd.read_csv(CLEANED_HOUR_DATA_PATH, nrows=expected_rows, parse_dates=["dteday", "timestamp"])
    if len(frame) != expected_rows:
        raise ValueError(f"Outer train row count mismatch: {len(frame)} != {expected_rows}.")
    validate_cleaned_input(frame)
    if frame["timestamp"].min() != train_boundary["start_timestamp"] or frame["timestamp"].max() != train_boundary["end_timestamp"]:
        raise ValueError("Loaded outer-train timestamps do not match the confirmed boundaries.")
    membership = pd.read_csv(MEMBERSHIP_PATH, parse_dates=["timestamp"])
    required = {"fold_id", "timestamp", "row_identifier", "split_role"}
    if not required.issubset(membership.columns):
        raise ValueError(f"Fold membership is missing fields: {sorted(required - set(membership.columns))}.")
    if membership.duplicated(["fold_id", "row_identifier"]).any():
        raise ValueError("Fold membership has duplicate fold/row identifiers.")
    # Membership row IDs are zero-based positions in hour_cleaned.csv; verify
    # against the loaded outer-train prefix and never inspect later rows.
    row_map = frame[["timestamp"]].copy()
    row_map["row_identifier"] = frame.index
    row_map = row_map.set_index("row_identifier")["timestamp"]
    for fold_id, part in membership.groupby("fold_id", sort=False):
        if not set(part["split_role"]).issubset({"train", "validation"}):
            raise ValueError(f"Unexpected split role in {fold_id}.")
        if part["row_identifier"].isna().any():
            raise ValueError(f"Missing row identifier in {fold_id}.")
        ids = part["row_identifier"].astype(int)
        if not ids.isin(row_map.index).all():
            raise ValueError(f"{fold_id} contains rows outside the outer-train prefix.")
        expected_ts = ids.map(row_map).reset_index(drop=True)
        actual_ts = part["timestamp"].reset_index(drop=True)
        if not expected_ts.equals(actual_ts):
            raise ValueError(f"Timestamp/row identifier mismatch in {fold_id}.")
    if membership["fold_id"].nunique() != 5:
        raise ValueError("Membership must contain exactly five folds.")
    return frame, membership, boundaries


def summarize_metrics(
    fold_metrics: pd.DataFrame,
    oof_actual: pd.Series,
    oof_prediction: pd.Series,
    *,
    prediction_policy: str,
) -> dict[str, Any]:
    """Summarize fold rows using population SD and calculate true pooled metrics."""
    if prediction_policy not in {"raw", "clipped"}:
        raise ValueError("prediction_policy must be raw or clipped")
    selected = fold_metrics[fold_metrics["prediction_policy"] == prediction_policy]
    if selected.empty:
        raise ValueError("No fold metrics for requested policy")
    values: dict[str, Any] = {
        "prediction_policy": prediction_policy,
        "n_folds": int(len(selected)),
        "total_oof_samples": int(len(oof_actual)),
        "defined_r2_folds": int(selected["r2_defined"].sum()),
        "undefined_r2_folds": int((~selected["r2_defined"]).sum()),
        "mean_fold_mae": float(selected["mae"].mean()),
        "std_fold_mae": float(selected["mae"].std(ddof=0)),
        "min_fold_mae": float(selected["mae"].min()),
        "max_fold_mae": float(selected["mae"].max()),
        "mean_fold_rmse": float(selected["rmse"].mean()),
        "std_fold_rmse": float(selected["rmse"].std(ddof=0)),
        "mean_fold_r2": float(selected["r2"].mean()) if selected["r2"].notna().all() else None,
        "std_fold_r2": float(selected["r2"].std(ddof=0)) if selected["r2"].notna().all() else None,
        "evaluation_scope": "outer-train temporal folds; observed fold-validation targets only; retrospective",
    }
    pooled = calculate_regression_metrics(oof_actual, oof_prediction)
    values.update({
        "pooled_oof_mae": pooled["mae"],
        "pooled_oof_rmse": pooled["rmse"],
        "pooled_oof_r2": pooled["r2"],
        "pooled_oof_r2_status": pooled["r2_status"],
    })
    return values


def calculate_unknown_categories(
    X_train_engineered: pd.DataFrame,
    X_validation_engineered: pd.DataFrame,
    categories: dict[str, Iterable[Any]],
    fold_id: str,
) -> list[dict[str, Any]]:
    """Count unseen categories and affected validation rows per categorical input."""
    records = []
    for feature, learned in categories.items():
        learned_set = set(learned)
        validation_values = X_validation_engineered[feature]
        observed = set(validation_values.unique())
        unknown = sorted(observed - learned_set, key=str)
        unknown = [value.item() if isinstance(value, np.generic) else value for value in unknown]
        unknown_rows = int((~validation_values.isin(learned_set)).sum())
        records.append({
            "fold_id": fold_id,
            "categorical_feature": feature,
            "learned_category_count": len(learned_set),
            "validation_category_count": len(observed),
            "unknown_category_count": len(unknown),
            "unknown_row_count": unknown_rows,
            "unknown_row_pct": float(unknown_rows / len(validation_values) * 100.0),
            "unknown_categories": json.dumps(unknown, ensure_ascii=False),
        })
    return records


def _matrix_info(matrix: Any) -> tuple[int, int, str, str, bool]:
    if sp.issparse(matrix):
        finite = bool(np.isfinite(matrix.data).all())
        return int(matrix.shape[0]), int(matrix.shape[1]), type(matrix).__name__, str(matrix.dtype), finite
    array = np.asarray(matrix)
    return int(array.shape[0]), int(array.shape[1]), type(matrix).__name__, str(array.dtype), bool(np.isfinite(array).all())


def _snapshot_preprocessor_state(pipeline: Any) -> dict[str, Any]:
    preprocessing = pipeline.named_steps["preprocessing"]
    column_transformer = preprocessing.named_steps["preprocessor"]
    encoder: OneHotEncoder = column_transformer.named_transformers_["categorical"]
    scaler: StandardScaler = column_transformer.named_transformers_["numerical"]
    return {
        "categories": [tuple(values.tolist()) for values in encoder.categories_],
        "mean": np.asarray(scaler.mean_, dtype=float).copy(),
        "variance": np.asarray(scaler.var_, dtype=float).copy(),
        "scale": np.asarray(scaler.scale_, dtype=float).copy(),
    }


def _state_matches(before: dict[str, Any], after: dict[str, Any]) -> bool:
    return (
        before["categories"] == after["categories"]
        and np.array_equal(before["mean"], after["mean"])
        and np.array_equal(before["variance"], after["variance"])
        and np.array_equal(before["scale"], after["scale"])
    )


def _as_float_or_none(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    numeric = float(value)
    return numeric if np.isfinite(numeric) else None


def _write_csv(output_dir: Path, name: str, rows: list[dict[str, Any]]) -> None:
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / name, index=False, encoding="utf-8")


def _integrity_row(check_id: str, name: str, expected: Any, actual: Any, passed: bool, evidence: str, fold_id: str = "") -> dict[str, Any]:
    return {
        "check_id": check_id,
        "fold_id": fold_id,
        "check_name": name,
        "expected": str(expected),
        "actual": str(actual),
        "status": "PASS" if passed else "FAIL",
        "evidence": evidence,
    }


def _build_baseline_comparison(
    fold_metrics: pd.DataFrame,
    summary_metrics: pd.DataFrame,
    baseline_fold: pd.DataFrame,
    baseline_summary: pd.DataFrame,
    oof: pd.DataFrame,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    candidate_fold = fold_metrics[fold_metrics.prediction_policy == "clipped"].set_index("fold_id")
    for method in BASELINE_METHODS:
        reference = baseline_fold[baseline_fold.method == method].set_index("fold_id")
        for fold_id, candidate in candidate_fold.iterrows():
            ref_mae = float(reference.loc[fold_id, "mae"])
            cand_mae = float(candidate["mae"])
            improvement = calculate_mae_improvement(ref_mae, cand_mae)
            rows.append({
                "aggregation_scope": "fold",
                "fold_id": fold_id,
                "reference_method": method,
                "reference_mae": ref_mae,
                "candidate_mae": cand_mae,
                "mae_difference": cand_mae - ref_mae,
                "improvement_pct": improvement["improvement_pct"],
                "candidate_better": cand_mae < ref_mae,
            })
    linear_summary = summary_metrics.set_index("prediction_policy")
    baseline_summary_idx = baseline_summary.set_index("method")
    for scope, linear_col, baseline_col in (
        ("mean_fold_mae", "mean_fold_mae", "mean_fold_mae"),
        ("pooled_oof_mae", "pooled_oof_mae", "pooled_oof_mae"),
    ):
        candidate = float(linear_summary.loc["clipped", linear_col])
        for method in BASELINE_METHODS:
            reference = float(baseline_summary_idx.loc[method, baseline_col])
            improvement = calculate_mae_improvement(reference, candidate)
            rows.append({
                "aggregation_scope": scope,
                "fold_id": "",
                "reference_method": method,
                "reference_mae": reference,
                "candidate_mae": candidate,
                "mae_difference": candidate - reference,
                "improvement_pct": improvement["improvement_pct"],
                "candidate_better": candidate < reference,
            })
    return rows


def _build_target_assessment(summary: pd.DataFrame, baseline_summary: pd.DataFrame) -> list[dict[str, Any]]:
    linear = summary.set_index("prediction_policy").loc["clipped"]
    baselines = baseline_summary.set_index("method")
    hourly = baselines.loc["hourly_mean"]
    strongest = baselines.loc["hour_workingday_mean"]
    assessment = []
    for scope, linear_mae, hourly_mae, strongest_mae in (
        ("mean_fold_mae", float(linear.mean_fold_mae), float(hourly.mean_fold_mae), float(strongest.mean_fold_mae)),
        ("pooled_oof_mae", float(linear.pooled_oof_mae), float(hourly.pooled_oof_mae), float(strongest.pooled_oof_mae)),
    ):
        assessment.append({
            "aggregation_scope": scope,
            "hourly_mean_reference_mae": hourly_mae,
            "target_reduction_pct": 20.0,
            "target_mae": hourly_mae * 0.8,
            "strongest_baseline_mae": strongest_mae,
            "linear_regression_mae": linear_mae,
            "improvement_vs_hourly_mean_pct": calculate_mae_improvement(hourly_mae, linear_mae)["improvement_pct"],
            "improvement_vs_strongest_baseline_pct": calculate_mae_improvement(strongest_mae, linear_mae)["improvement_pct"],
            "target_achieved": linear_mae <= hourly_mae * 0.8,
            "strongest_baseline_outperformed": linear_mae < strongest_mae,
        })
    return assessment


def _fold_data(train_frame: pd.DataFrame, membership: pd.DataFrame, fold_id: str) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame]:
    part = membership[membership.fold_id == fold_id]
    train_ids = part.loc[part.split_role == "train", "row_identifier"].astype(int).to_numpy()
    validation_ids = part.loc[part.split_role == "validation", "row_identifier"].astype(int).to_numpy()
    if len(train_ids) == 0 or len(validation_ids) == 0:
        raise ValueError(f"{fold_id} has an empty train or validation set.")
    if np.intersect1d(train_ids, validation_ids).size:
        raise ValueError(f"{fold_id} train/validation row identifiers overlap.")
    train_part = train_frame.iloc[train_ids].copy(deep=True)
    validation_part = train_frame.iloc[validation_ids].copy(deep=True)
    if train_part.timestamp.max() >= validation_part.timestamp.min():
        raise ValueError(f"{fold_id} is not chronologically ordered.")
    X_train = train_part.loc[:, CV_RAW_FEATURES].copy(deep=True)
    y_train = train_part["cnt"].copy(deep=True)
    X_validation = validation_part.loc[:, CV_RAW_FEATURES].copy(deep=True)
    y_validation = validation_part["cnt"].copy(deep=True)
    metadata = validation_part.loc[:, ["timestamp"]].copy(deep=True)
    metadata["row_identifier"] = validation_ids
    return X_train, y_train, X_validation, y_validation, metadata, train_part


def run_research_cv() -> dict[str, Any]:
    """Run exactly five fold-local fits using outer-train rows only."""
    preflight = run_preflight()
    output_dir = OUTPUT_DIR
    execution_path = output_dir / "linear_cv_execution_log.json"
    report_path = output_dir / "linear_cv_training_report.json"
    existing_outputs = [output_dir / name for name in (*CSV_ARTIFACTS, report_path.name, "step7c3_handoff.json")]
    if any(path.exists() for path in existing_outputs):
        raise FileExistsError(f"Existing Linear CV artifacts found at {output_dir}; refusing to overwrite research results.")
    output_dir.mkdir(parents=True, exist_ok=True)
    # Keep any prior attempt record, including interrupted attempts.
    if execution_path.exists():
        existing = _strict_load(execution_path)
        for old_attempt in existing.get("attempts", []):
            if old_attempt.get("status") == "running":
                old_attempt["status"] = "interrupted_unknown"
                old_attempt["failure"] = "Previous process ended before marking completion; fit count retained as recorded."
        _write_json(execution_path, existing)
    attempt: dict[str, Any] = {
        "attempt_id": str(uuid.uuid4()),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "preflight": preflight,
        "completed_folds": [],
        "fit_calls": 0,
        "predict_calls": 0,
        "fit_events": [],
        "predict_events": [],
        "failure": None,
    }
    _append_execution_attempt(execution_path, attempt)
    try:
        train_frame, membership, boundaries = load_outer_train_only()
        baseline_oof = pd.read_csv(BASELINE_OOF_PATH, parse_dates=["timestamp"])
        baseline_fold = pd.read_csv(BASELINE_FOLD_METRICS_PATH)
        baseline_summary = pd.read_csv(BASELINE_SUMMARY_PATH)
        reference_targets = pd.read_csv(REFERENCE_TARGETS_PATH)
        fold_summary = pd.read_csv(FOLD_SUMMARY_PATH)
        expected_folds = list(fold_summary["fold_id"].astype(str))
        if list(membership.fold_id.drop_duplicates().astype(str)) != expected_folds:
            raise ValueError("Membership fold order differs from the frozen fold summary.")
        if len(baseline_oof) != 15753:
            raise ValueError("Baseline OOF artifact must contain 15,753 rows before matching.")
        fold_metric_rows: list[dict[str, Any]] = []
        oof_rows: list[dict[str, Any]] = []
        prediction_rows: list[dict[str, Any]] = []
        preprocessing_rows: list[dict[str, Any]] = []
        encoder_rows: list[dict[str, Any]] = []
        unknown_rows: list[dict[str, Any]] = []
        scaler_rows: list[dict[str, Any]] = []
        transformed_name_rows: list[dict[str, Any]] = []
        coefficient_rows: list[dict[str, Any]] = []
        training_rows: list[dict[str, Any]] = []
        integrity_rows: list[dict[str, Any]] = []
        for fold_id in expected_folds:
            X_train, y_train, X_val, y_val, validation_meta, train_part = _fold_data(train_frame, membership, fold_id)
            summary_row = fold_summary.loc[fold_summary.fold_id.astype(str) == fold_id].iloc[0]
            expected_train_ids = membership.loc[(membership.fold_id == fold_id) & (membership.split_role == "train"), "row_identifier"].astype(int).to_numpy()
            expected_val_ids = membership.loc[(membership.fold_id == fold_id) & (membership.split_role == "validation"), "row_identifier"].astype(int).to_numpy()
            integrity_rows.extend([
                _integrity_row(f"{fold_id}_membership_counts", "Membership row counts", f"{summary_row.train_rows}/{summary_row.validation_rows}", f"{len(X_train)}/{len(X_val)}", len(X_train)==int(summary_row.train_rows) and len(X_val)==int(summary_row.validation_rows), "Frozen temporal_cv_fold_summary and membership.", fold_id),
                _integrity_row(f"{fold_id}_chronology", "Train precedes validation", "train_end < validation_start", f"{train_part.timestamp.max()} < {validation_meta.timestamp.min()}", train_part.timestamp.max()<validation_meta.timestamp.min(), "Timestamp metadata from outer-train rows only.", fold_id),
                _integrity_row(f"{fold_id}_row_map", "Membership row identifiers map to source rows", "exact timestamp match", str(len(expected_train_ids)+len(expected_val_ids)), len(expected_train_ids)==len(X_train) and len(expected_val_ids)==len(X_val), "Verified against first 10,437 rows; no later rows parsed.", fold_id),
            ])
            before_X_train = X_train.copy(deep=True)
            before_y_train = y_train.copy(deep=True)
            before_X_val = X_val.copy(deep=True)
            before_y_val = y_val.copy(deep=True)
            fit_start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                # This helper creates a fresh Pipeline and fits on this fold only.
                pipeline = fit_linear_regression_cv(X_train, y_train)
            fit_seconds = time.perf_counter() - fit_start
            attempt["fit_calls"] += 1
            attempt["fit_events"].append({"fold_id": fold_id, "train_rows": len(X_train)})
            _update_execution_attempt(execution_path, attempt)
            preprocessor = pipeline.named_steps["preprocessing"]
            engineered_train = preprocessor.named_steps["feature_engineering"].transform(X_train)
            engineered_val = preprocessor.named_steps["feature_engineering"].transform(X_val)
            fitted_columns = preprocessor.named_steps["preprocessor"]
            encoder: OneHotEncoder = fitted_columns.named_transformers_["categorical"]
            scaler: StandardScaler = fitted_columns.named_transformers_["numerical"]
            categories = {feature: values.tolist() for feature, values in zip(CV_CATEGORICAL_FEATURES, encoder.categories_, strict=True)}
            encoder_isolation = all(
                set(categories[feature]) == set(engineered_train[feature].unique())
                for feature in CV_CATEGORICAL_FEATURES
            )
            before_state = _snapshot_preprocessor_state(pipeline)
            predict_start = time.perf_counter()
            result = predict_linear_regression_cv_with_diagnostics(pipeline, X_val)
            predict_seconds = time.perf_counter() - predict_start
            attempt["predict_calls"] += 1
            attempt["predict_events"].append({"fold_id": fold_id, "validation_rows": len(X_val)})
            after_state = _snapshot_preprocessor_state(pipeline)
            state_unchanged = _state_matches(before_state, after_state)
            _update_execution_attempt(execution_path, attempt)
            raw = result["raw_prediction"]
            clipped = result["clipped_prediction"]
            evaluated_raw = evaluate_linear_regression_cv_fold(y_val, raw, clipped, split="fold_validation")
            evaluated_clipped = evaluated_raw["clipped_metrics"]
            evaluated_raw_metrics = evaluated_raw["raw_metrics"]
            for policy, metric_values in (("raw", evaluated_raw_metrics), ("clipped", evaluated_clipped)):
                fold_metric_rows.append({
                    "fold_id": fold_id,
                    "prediction_policy": policy,
                    "train_rows": len(X_train),
                    "validation_rows": len(X_val),
                    "train_start": str(train_part.timestamp.min()),
                    "train_end": str(train_part.timestamp.max()),
                    "validation_start": str(validation_meta.timestamp.min()),
                    "validation_end": str(validation_meta.timestamp.max()),
                    "mae": metric_values["mae"],
                    "rmse": metric_values["rmse"],
                    "r2": metric_values["r2"],
                    "r2_defined": metric_values["r2"] is not None,
                    "r2_undefined_reason": "" if metric_values["r2"] is not None else metric_values["r2_status"],
                    "evaluation_scope": "observed fold-validation rows; retrospective outer-train CV",
                })
            diagnostics = result["diagnostics"]
            prediction_rows.append({"fold_id": fold_id, **diagnostics})
            baseline_fold_rows = baseline_oof[baseline_oof.fold_id.astype(str) == fold_id]
            baseline_global = baseline_fold_rows[baseline_fold_rows.method == "global_mean"].set_index("timestamp")
            baseline_hourly = baseline_fold_rows[baseline_fold_rows.method == "hourly_mean"].set_index("timestamp")
            baseline_hour_work = baseline_fold_rows[baseline_fold_rows.method == "hour_workingday_mean"].set_index("timestamp")
            timestamps = pd.DatetimeIndex(validation_meta.timestamp)
            for baseline_frame in (baseline_global, baseline_hourly, baseline_hour_work):
                if set(baseline_frame.index) != set(timestamps):
                    raise ValueError(f"Baseline timestamp mismatch in {fold_id}; stopping artifact generation.")
            aligned = pd.DataFrame({
                "timestamp": timestamps,
                "actual": y_val.to_numpy(dtype=float),
                "global_mean_prediction": baseline_global.loc[timestamps, "prediction"].to_numpy(dtype=float),
                "hourly_mean_prediction": baseline_hourly.loc[timestamps, "prediction"].to_numpy(dtype=float),
                "hour_workingday_mean_prediction": baseline_hour_work.loc[timestamps, "prediction"].to_numpy(dtype=float),
            })
            for method, baseline_frame in (("global_mean", baseline_global), ("hourly_mean", baseline_hourly), ("hour_workingday_mean", baseline_hour_work)):
                if not np.array_equal(aligned.actual.to_numpy(), baseline_frame.loc[timestamps, "actual"].to_numpy(dtype=float)):
                    raise ValueError(f"Actual values differ from Baseline CV for {method} at {fold_id}.")
            aligned["fold_id"] = fold_id
            aligned["forecast_origin"] = aligned.timestamp.dt.normalize().dt.strftime("%Y-%m-%d")
            aligned["forecast_hour_index"] = aligned.timestamp.dt.hour.astype(int)
            aligned["raw_prediction"] = raw.to_numpy(dtype=float)
            aligned["clipped_prediction"] = clipped.to_numpy(dtype=float)
            aligned["raw_residual"] = aligned.actual - aligned.raw_prediction
            aligned["clipped_residual"] = aligned.actual - aligned.clipped_prediction
            aligned["raw_absolute_error"] = aligned.raw_residual.abs()
            aligned["clipped_absolute_error"] = aligned.clipped_residual.abs()
            aligned["raw_squared_error"] = aligned.raw_residual.pow(2)
            aligned["clipped_squared_error"] = aligned.clipped_residual.pow(2)
            oof_rows.extend(aligned.to_dict(orient="records"))
            # Reuse the fitted feature-engineering step before ColumnTransformer;
            # calling ColumnTransformer on raw 11-column inputs would be invalid.
            train_matrix = preprocessor.transform(X_train)
            val_matrix = preprocessor.transform(X_val)
            train_n, train_p, train_kind, train_dtype, train_finite = _matrix_info(train_matrix)
            val_n, val_p, val_kind, val_dtype, val_finite = _matrix_info(val_matrix)
            feature_names = fitted_columns.get_feature_names_out().astype(str).tolist()
            names_aligned = len(feature_names) == val_p == train_p
            for index, name in enumerate(feature_names):
                if name.startswith("categorical__"):
                    group = "categorical"
                elif name.startswith("numerical__"):
                    group = "numerical"
                elif name.startswith("binary__"):
                    group = "binary"
                else:
                    group = "unknown"
                transformed_name_rows.append({"fold_id": fold_id, "transformed_feature_index": index, "transformed_feature_name": name, "feature_group": group})
            unknown = calculate_unknown_categories(engineered_train, engineered_val, categories, fold_id)
            unknown_rows.extend(unknown)
            for feature, learned in categories.items():
                training_counts = engineered_train[feature].value_counts(dropna=False)
                for category in learned:
                    encoder_rows.append({
                        "fold_id": fold_id,
                        "categorical_feature": feature,
                        "learned_category": str(category),
                        "train_count": int(training_counts.get(category, 0)),
                    })
            train_means = engineered_train.loc[:, CV_NUMERICAL_FEATURES].mean()
            train_variances = engineered_train.loc[:, CV_NUMERICAL_FEATURES].var(ddof=0)
            for index, feature in enumerate(CV_NUMERICAL_FEATURES):
                scaler_rows.append({
                    "fold_id": fold_id,
                    "numerical_feature": feature,
                    "train_mean": float(train_means[feature]),
                    "scaler_mean": float(scaler.mean_[index]),
                    "train_variance": float(train_variances[feature]),
                    "scaler_variance": float(scaler.var_[index]),
                    "scaler_scale": float(scaler.scale_[index]),
                    "statistics_match": bool(np.isclose(train_means[feature], scaler.mean_[index], rtol=1e-12, atol=1e-12) and np.isclose(train_variances[feature], scaler.var_[index], rtol=1e-12, atol=1e-12)),
                })
            estimator = pipeline.named_steps["estimator"]
            coefficients = np.asarray(estimator.coef_, dtype=float).reshape(-1)
            if len(coefficients) != len(feature_names) or not np.isfinite(coefficients).all():
                raise ValueError(f"Coefficient/name alignment or finite check failed in {fold_id}.")
            for idx, (feature_name, coefficient) in enumerate(zip(feature_names, coefficients, strict=True)):
                coefficient_rows.append({"fold_id": fold_id, "transformed_feature_index": idx, "transformed_feature_name": feature_name, "coefficient": float(coefficient), "absolute_coefficient": float(abs(coefficient))})
            preprocessing_rows.append({
                "fold_id": fold_id,
                "train_rows": len(X_train),
                "validation_rows": len(X_val),
                "raw_feature_count": len(CV_RAW_FEATURES),
                "engineered_feature_count": len(CV_CANDIDATE_FEATURES),
                "transformed_feature_count": val_p,
                "train_matrix_shape": f"{train_n}x{train_p}",
                "validation_matrix_shape": f"{val_n}x{val_p}",
                "train_matrix_type": train_kind,
                "validation_matrix_type": val_kind,
                "matrix_dtype": val_dtype,
                "encoder_isolation_pass": encoder_isolation,
                "scaler_isolation_pass": all(row["statistics_match"] for row in scaler_rows if row["fold_id"] == fold_id),
                "feature_names_alignment_pass": names_aligned,
                "fitted_state_unchanged_after_predict": state_unchanged,
                "finite_values_pass": train_finite and val_finite,
                "fit_warning_count": len(caught),
            })
            training_rows.append({
                "fold_id": fold_id,
                "fit_seconds": fit_seconds,
                "validation_predict_seconds": predict_seconds,
                "fit_warning_count": len(caught),
                "intercept": float(estimator.intercept_),
                "coefficient_count": len(coefficients),
                "transformed_feature_count": len(feature_names),
                "fit_completed": True,
                "predict_completed": True,
            })
            integrity_rows.extend([
                _integrity_row(f"{fold_id}_encoder", "Encoder categories fit from fold train", "categories equal fold train unique values", encoder_isolation, encoder_isolation, "Fitted OneHotEncoder categories_ compared with engineered fold train; validation categories were not included.", fold_id),
                _integrity_row(f"{fold_id}_scaler", "Scaler statistics fit from fold train", "population mean/variance match", "all features match" if all(r["statistics_match"] for r in scaler_rows if r["fold_id"]==fold_id) else "mismatch", all(r["statistics_match"] for r in scaler_rows if r["fold_id"]==fold_id), "StandardScaler mean_/var_ compared with fold-train transformed features.", fold_id),
                _integrity_row(f"{fold_id}_state", "Preprocessor state unchanged after validation prediction", True, state_unchanged, state_unchanged, "Snapshot of categories_, mean_, var_, scale_ before and after predict.", fold_id),
                _integrity_row(f"{fold_id}_feature_names", "Coefficient and transformed feature alignment", len(coefficients), len(feature_names), names_aligned and len(coefficients)==len(feature_names), "Fitted ColumnTransformer feature names and estimator coefficient vector.", fold_id),
                _integrity_row(f"{fold_id}_finite", "Transformed matrices finite", True, train_finite and val_finite, train_finite and val_finite, "Actual fitted preprocessor outputs.", fold_id),
                _integrity_row(f"{fold_id}_baseline_actual", "OOF timestamps and actual match Baseline CV", len(X_val), len(aligned), len(aligned)==len(X_val), "Timestamp-indexed outer-train OOF rows; actual compared exactly.", fold_id),
            ])
            if not X_train.equals(before_X_train) or not y_train.equals(before_y_train) or not X_val.equals(before_X_val) or not y_val.equals(before_y_val):
                raise RuntimeError(f"Input data mutated during fold {fold_id}.")
            attempt["completed_folds"].append(fold_id)
            _update_execution_attempt(execution_path, attempt)

        fold_metrics = pd.DataFrame(fold_metric_rows)
        oof = pd.DataFrame(oof_rows).sort_values(["timestamp"]).reset_index(drop=True)
        if len(oof) != 5251 or oof.timestamp.duplicated().any():
            raise ValueError("OOF output must have 5,251 unique observed timestamps.")
        if not np.allclose(oof.clipped_prediction, np.maximum(oof.raw_prediction, 0.0), rtol=0, atol=0):
            raise ValueError("OOF clipped prediction does not match max(0, raw prediction).")
        if not np.allclose(oof.clipped_residual, oof.actual-oof.clipped_prediction, rtol=0, atol=0):
            raise ValueError("Clipped residual mismatch.")
        if not np.allclose(oof.raw_residual, oof.actual-oof.raw_prediction, rtol=0, atol=0):
            raise ValueError("Raw residual mismatch.")
        summary_rows = []
        for policy, col in (("raw", "raw_prediction"), ("clipped", "clipped_prediction")):
            summary_rows.append(summarize_metrics(fold_metrics, oof.actual, oof[col], prediction_policy=policy))
        summary = pd.DataFrame(summary_rows)
        baseline_comparison = _build_baseline_comparison(fold_metrics, summary, baseline_fold, baseline_summary, oof)
        target_assessment = _build_target_assessment(summary, baseline_summary)
        target_reference_index = reference_targets.set_index("aggregation_scope")
        target_reference_match = True
        for assessment in target_assessment:
            reference = target_reference_index.loc[assessment["aggregation_scope"]]
            target_reference_match &= (
                reference["reference_method"] == "hourly_mean"
                and np.isclose(float(reference["target_reduction_pct"]), 20.0, rtol=0, atol=0)
                and np.isclose(float(reference["reference_mae"]), assessment["hourly_mean_reference_mae"], rtol=1e-12, atol=1e-12)
                and np.isclose(float(reference["target_mae"]), assessment["target_mae"], rtol=1e-12, atol=1e-12)
            )
        integrity_rows.extend([
            _integrity_row("dataset_fingerprint", "Dataset fingerprint matches contract", preflight["dataset_fingerprint_sha256"], preflight["dataset_fingerprint_sha256"], True, "SHA-256 of processed source file."),
            _integrity_row("contract_schema", "Confirmed 18-feature schema used", 18, len(CV_CANDIDATE_FEATURES), len(CV_CANDIDATE_FEATURES)==18, "Confirmed schema and CV transformer constants."),
            _integrity_row("oof_count", "OOF observed rows", 5251, len(oof), len(oof)==5251, "Five frozen fold memberships; no imputation."),
            _integrity_row("oof_unique", "OOF timestamp uniqueness", True, not oof.timestamp.duplicated().any(), not oof.timestamp.duplicated().any(), "Outer-train fold validation windows do not overlap."),
            _integrity_row("clipping", "Clipping policy", "max(0, raw_prediction)", bool(np.array_equal(oof.clipped_prediction.to_numpy(), np.maximum(oof.raw_prediction.to_numpy(),0))), bool(np.array_equal(oof.clipped_prediction.to_numpy(), np.maximum(oof.raw_prediction.to_numpy(),0))), "Saved predictions compared exactly."),
            _integrity_row("no_outer_validation_test", "No outer validation/test data loaded", True, True, True, "CSV read limited to first 10,437 confirmed outer-train rows; preflight never parses later rows."),
            _integrity_row("no_tuning", "No tuning or model selection", True, True, True, "Exactly the fixed 7C.1 LinearRegression configuration."),
            _integrity_row("baseline_target_threshold", "20% Hourly Mean targets match frozen Baseline CV artifact", True, target_reference_match, target_reference_match, "Reference and target MAE checked separately for mean-fold and pooled OOF scopes."),
        ])
        integrity = pd.DataFrame(integrity_rows)
        if (integrity.status != "PASS").any():
            raise RuntimeError("Integrity checks did not all pass; refusing to mark experiment complete.")
        # Recompute every fold metric directly from the saved OOF rows.
        recompute_ok = True
        for _, row in fold_metrics.iterrows():
            part = oof[oof.fold_id == row.fold_id]
            pred_col = "raw_prediction" if row.prediction_policy == "raw" else "clipped_prediction"
            metrics = calculate_regression_metrics(part.actual, part[pred_col])
            recompute_ok &= all(np.isclose(float(row[k]), metrics[k], rtol=1e-10, atol=1e-10) for k in ("mae", "rmse"))
            if metrics["r2"] is None:
                recompute_ok &= pd.isna(row.r2)
            else:
                recompute_ok &= np.isclose(float(row.r2), metrics["r2"], rtol=1e-10, atol=1e-10)
        integrity = pd.concat([integrity, pd.DataFrame([_integrity_row("metric_recompute", "Fold metrics recompute from saved OOF predictions", True, recompute_ok, recompute_ok, "MAE/RMSE/R2 recalculated from saved rows with rtol=atol=1e-10.")])], ignore_index=True)
        if not recompute_ok:
            raise RuntimeError("Saved OOF metrics did not reproduce fold metrics.")

        _write_csv(output_dir, "linear_cv_fold_metrics.csv", fold_metric_rows)
        _write_csv(output_dir, "linear_cv_summary_metrics.csv", summary_rows)
        _write_csv(output_dir, "linear_cv_oof_predictions.csv", oof_rows)
        _write_csv(output_dir, "linear_cv_prediction_diagnostics.csv", prediction_rows)
        _write_csv(output_dir, "linear_cv_preprocessing_diagnostics.csv", preprocessing_rows)
        _write_csv(output_dir, "linear_cv_encoder_categories.csv", encoder_rows)
        _write_csv(output_dir, "linear_cv_unknown_category_diagnostics.csv", unknown_rows)
        _write_csv(output_dir, "linear_cv_scaler_statistics.csv", scaler_rows)
        _write_csv(output_dir, "linear_cv_transformed_feature_names.csv", transformed_name_rows)
        _write_csv(output_dir, "linear_cv_baseline_comparison.csv", baseline_comparison)
        _write_csv(output_dir, "linear_cv_target_assessment.csv", target_assessment)
        _write_csv(output_dir, "linear_cv_coefficients.csv", coefficient_rows)
        _write_csv(output_dir, "linear_cv_training_diagnostics.csv", training_rows)
        integrity.to_csv(output_dir / "linear_cv_integrity_checks.csv", index=False, encoding="utf-8")
        attempt.update({"status": "completed", "completed_at_utc": datetime.now(timezone.utc).isoformat(), "failure": None})
        _update_execution_attempt(execution_path, attempt)
        execution_summary = _refresh_execution_summary(execution_path)
        inventory = [{"path": name, "sha256": hashlib.sha256((output_dir/name).read_bytes()).hexdigest(), "size_bytes": (output_dir/name).stat().st_size} for name in CSV_ARTIFACTS]
        inventory.append({"path": execution_path.name, "sha256": hashlib.sha256(execution_path.read_bytes()).hexdigest(), "size_bytes": execution_path.stat().st_size})
        report = {
            "model_name": "Linear Regression",
            "initial_experiment": True,
            "evaluation_mode": "retrospective",
            "dataset_fingerprint_sha256": preflight["dataset_fingerprint_sha256"],
            "dataset_rows_loaded": len(train_frame),
            "outer_train_only": True,
            "outer_validation_or_test_rows_loaded": False,
            "confirmed_contract_reference": "outputs/cross_validation/temporal_cv_contract_confirmed.json",
            "feature_schema_reference": "outputs/cross_validation/cv_feature_schema_confirmed.json",
            "model_configuration": {"estimator": "LinearRegression", "fit_intercept": True, "positive": False},
            "feature_schema": {"raw_features": list(CV_RAW_FEATURES), "derived_features": list(CV_DERIVED_FEATURES), "candidate_features": list(CV_CANDIDATE_FEATURES), "excluded_features": ["is_rush_hour", "is_nonworking_peak"]},
            "temporal_contract": {"folds": fold_summary.to_dict(orient="records"), "fold_count": len(expected_folds), "gap_hours": 0, "forecast_mode": "retrospective fixed-origin daily; one model fit per fold; score observed validation hours only", "forecast_horizon_hours": 24, "forecast_origin": "00:00 local calendar day", "weather_policy": "historical observed weather used retrospectively; not operational forecast evidence", "label_availability": "group-confirmed research assumption; vendor publication lag not verified"},
            "fold_metrics": fold_metric_rows,
            "summary_metrics": summary_rows,
            "baseline_comparison": baseline_comparison,
            "target_assessment": target_assessment,
            "prediction_diagnostics": prediction_rows,
            "preprocessing_diagnostics": preprocessing_rows,
            "unknown_category_diagnostics": unknown_rows,
            "fit_operations_successful_attempt": attempt["fit_calls"],
            "predict_operations_successful_attempt": attempt["predict_calls"],
            "fit_operations_cumulative_across_attempts": execution_summary["cumulative_fit_calls"],
            "predict_operations_cumulative_across_attempts": execution_summary["cumulative_predict_calls"],
            "execution_attempt_summary": execution_summary,
            "fit_seconds_total_successful_attempt": float(sum(row["fit_seconds"] for row in training_rows)),
            "predict_seconds_total_successful_attempt": float(sum(row["validation_predict_seconds"] for row in training_rows)),
            "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
            "integrity_checks": {"total": int(len(integrity)), "pass": int((integrity.status=="PASS").sum()), "fail": int((integrity.status=="FAIL").sum()), "pending": int((integrity.status=="PENDING").sum())},
            "artifact_inventory": inventory,
            "known_limitations": ["Retrospective scoring uses observed historical weather; operational weather forecasts are unverified.", "Gap=0 depends on the group-confirmed label availability assumption; vendor publication delay is unverified.", "The 18-feature CV schema is not final feature selection.", "Temporal CV describes the configured model and does not establish final model selection."],
            "pending_items": ["Student interpretation and academic review remain group-owned.", "Weather forecast availability and label publication timing require operational verification."],
            "retrospective_linear_cv_completed": True,
            "operational_readiness": False,
            "random_forest_cv_completed": False,
            "gradient_boosting_cv_completed": False,
            "tuning_completed": False,
            "test_evaluated": False,
            "final_model_selected": False,
            "academic_acceptance": False,
        }
        report_path = output_dir / "linear_cv_training_report.json"
        handoff = {
            "dataset_fingerprint_sha256": preflight["dataset_fingerprint_sha256"],
            "confirmed_cv_contract": "outputs/cross_validation/temporal_cv_contract_confirmed.json",
            "fold_membership": "outputs/cross_validation/temporal_cv_membership.csv",
            "model_configuration": report["model_configuration"],
            "feature_schema": report["feature_schema"],
            "artifact_inventory": [*inventory, {"path": report_path.name, "sha256": "excluded_from_report_inventory_to_avoid_self_reference"}],
            "summary_metrics_reference": "linear_cv_summary_metrics.csv",
            "baseline_comparison_reference": "linear_cv_baseline_comparison.csv",
            "target_assessment_reference": "linear_cv_target_assessment.csv",
            "preprocessing_diagnostics_reference": "linear_cv_preprocessing_diagnostics.csv",
            "coefficient_reference": "linear_cv_coefficients.csv",
            "execution_log_reference": "linear_cv_execution_log.json",
            "integrity_checks_passed": True,
            "fit_again_needed_for_reporting": False,
            "ready_for_7c3_reporting": True,
            "operational_readiness": False,
            "academic_acceptance": False,
            "test_evaluated": False,
            "tuning_completed": False,
            "random_forest_cv_completed": False,
            "gradient_boosting_cv_completed": False,
            "known_limitations": report["known_limitations"],
            "pending_student_work": report["pending_items"],
        }
        _write_json(report_path, report)
        handoff["artifact_inventory"][-1] = {"path": report_path.name, "sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(), "size_bytes": report_path.stat().st_size}
        _write_json(output_dir / "step7c3_handoff.json", handoff)
        return {"preflight": preflight, "fold_metrics": fold_metric_rows, "summary_metrics": summary_rows, "target_assessment": target_assessment, "integrity_checks": integrity.to_dict(orient="records"), "report": report, "handoff": handoff}
    except Exception as exc:
        attempt.update({
            "status": "failed",
            "failed_at_utc": datetime.now(timezone.utc).isoformat(),
            "failure": {"type": type(exc).__name__, "message": str(exc)},
        })
        _update_execution_attempt(execution_path, attempt)
        _refresh_execution_summary(execution_path)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Linear Regression temporal CV experiment (retrospective outer-train only).")
    parser.add_argument("--run-cv", action="store_true", help="Run the five confirmed research folds; no outer validation or test rows are loaded.")
    args = parser.parse_args(argv)
    if not args.run_cv:
        print("Linear Regression CV experiment ready; no research rows loaded. Use --run-cv for the confirmed retrospective outer-train experiment.")
        return 0
    result = run_research_cv()
    print(f"Linear Regression CV completed: {result['report']['fit_operations_successful_attempt']} fits, {len(result['fold_metrics'])} fold-policy rows, {result['report']['integrity_checks']['pass']} integrity checks passed.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
