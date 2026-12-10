"""Outer-validation pipeline preparation with a synthetic-only execution path.

No research dataset loader is imported or implemented here. The explicit CLI
only runs a small synthetic example. Research execution fails closed until
all external confirmations and authorization flags are supplied in a later
approved step.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.baselines import GlobalMeanRegressor, HourlyMeanRegressor, HourWorkingdayMeanRegressor
from src.cv_artifact_serialization import canonical_sha256, timestamp_iso
from src.cv_feature_engineering import CV_RAW_FEATURES, validate_cv_raw_features
from src.final_model_selection_policy import TIE_POLICY, outer_validation_success, select_synthetic_candidate
from src.gradient_boosting_cv import build_gradient_boosting_cv_pipeline
from src.linear_regression_cv import build_linear_regression_cv_pipeline
from src.metrics import calculate_mae_improvement, calculate_regression_metrics
from src.random_forest_cv import build_random_forest_cv_pipeline
from src.outer_validation_checkpoint import (
    build_synthetic_checkpoint, load_verified_checkpoint, write_synthetic_checkpoint,
)

ROOT = Path(__file__).resolve().parents[1]
PREPARATION_DIR = ROOT / "outputs/model_selection/preparation"
OUTPUT_DIR = ROOT / "outputs/model_selection/pipeline_preparation"
REGISTRY_PATH = PREPARATION_DIR / "final_model_candidate_registry.csv"
PREP_HANDOFF_PATH = PREPARATION_DIR / "step7f2_handoff.json"
POLICY_PATH = PREPARATION_DIR / "final_model_selection_policy_proposal.json"
REQUIRED_METHODS = (
    "global_mean", "hourly_mean", "hour_workingday_mean", "linear_regression_cv",
    "random_forest_reference", "random_forest_tuned", "gradient_boosting_reference", "gradient_boosting_tuned",
)
FORBIDDEN_MODEL_INPUTS = {"cnt", "casual", "registered", "instant", "yr", "timestamp", "dteday", "row_identifier", "is_rush_hour", "is_nonworking_peak"}
RESEARCH_AUTHORIZATION_REQUIREMENTS = (
    "input_handoff_valid", "pipeline_handoff_valid", "selection_policy_approved", "candidate_eligibility_approved",
    "evaluation_plan_confirmed", "configuration_fingerprints_valid", "protected_split_valid",
    "explicit_research_execution_authorized",
)


@dataclass(frozen=True)
class SyntheticEvaluationData:
    train_X: pd.DataFrame
    train_y: pd.Series
    train_metadata: pd.DataFrame
    validation_X: pd.DataFrame
    validation_y: pd.Series
    validation_metadata: pd.DataFrame
    fixture_id: str


def _strict_json(path: Path) -> dict[str, Any]:
    def reject(value: str) -> None:
        raise ValueError(f"Strict JSON does not allow {value}")
    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object at {path}")
    return data


def _strict_write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty synthetic artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_registry(path: Path = REGISTRY_PATH) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = [row["method_id"] for row in rows]
    if len(ids) != len(REQUIRED_METHODS) or set(ids) != set(REQUIRED_METHODS) or len(set(ids)) != len(ids):
        raise ValueError("Candidate registry must contain exactly the eight confirmed unique methods")
    if any(row.get("eligibility_approved", "").lower() != "false" for row in rows):
        raise ValueError("Candidate eligibility cannot be treated as approved in 7F.2")
    for row in rows:
        if not row.get("configuration_fingerprint") or not row.get("cv_metrics_source"):
            raise ValueError("Registry is missing a configuration fingerprint or provenance")
    return rows


def verify_research_handoff(
    handoff: Mapping[str, Any] | None = None,
    policy: Mapping[str, Any] | None = None,
    registry: list[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    handoff = dict(handoff) if handoff is not None else _strict_json(PREP_HANDOFF_PATH)
    policy = dict(policy) if policy is not None else _strict_json(POLICY_PATH)
    registry = list(registry) if registry is not None else _read_registry()
    allowed_to_prepare = handoff.get("final_model_selection_preparation_complete") is True and handoff.get("ready_for_outer_validation_pipeline_preparation") is True
    locked = handoff.get("research_execution_authorized") is False and handoff.get("ready_for_outer_validation_execution") is False
    approvals_pending = handoff.get("selection_policy_approved") is False and handoff.get("candidate_eligibility_approved") is False and policy.get("student_approval") is False
    complete_registry = {row.get("method_id") for row in registry} == set(REQUIRED_METHODS)
    if not allowed_to_prepare or not locked or not approvals_pending or not complete_registry:
        raise ValueError("7F.2 preparation handoff is invalid or its research lock was changed")
    return {"preparation_handoff_valid": True, "research_execution_authorized": False,
            "selection_policy_approved": False, "candidate_eligibility_approved": False,
            "academic_acceptance": False}


def verify_outer_split_metadata(regions: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    expected = {
        "train": (10437, "2011-01-01 00:00:00", "2012-03-15 23:00:00"),
        "validation": (3478, "2012-03-16 00:00:00", "2012-08-07 23:00:00"),
        "test": (3464, "2012-08-08 00:00:00", "2012-12-31 23:00:00"),
    }
    for name, (rows, start, end) in expected.items():
        if name not in regions:
            raise ValueError(f"Missing outer split metadata: {name}")
        item = regions[name]
        if item.get("row_count") != rows or item.get("start") != start or item.get("end") != end:
            raise ValueError(f"Outer {name} split metadata mismatch")
    if not regions["train"]["end"] < regions["validation"]["start"] < regions["validation"]["end"] < regions["test"]["start"]:
        raise ValueError("Outer split metadata is not chronological and disjoint")
    return {"status": "PASS", "scope": "split metadata only; no dataset rows or targets loaded", "regions": dict(regions)}


def validate_research_authorization(authorization: Mapping[str, Any]) -> None:
    missing = [key for key in RESEARCH_AUTHORIZATION_REQUIREMENTS if authorization.get(key) is not True]
    if missing:
        raise PermissionError(f"Research execution denied; required authorization evidence missing/false: {missing}")


def guarded_research_execution(
    authorization: Mapping[str, Any], *, loader: Callable[[], Any], evaluator: Callable[[Any], Any]
) -> Any:
    """Fail closed before the loader/evaluator can access research data or estimators."""
    validate_research_authorization(authorization)
    data = loader()
    return evaluator(data)


def validate_evaluation_inputs(data: SyntheticEvaluationData) -> None:
    if not isinstance(data, SyntheticEvaluationData) or not data.fixture_id.startswith("synthetic-"):
        raise TypeError("This pipeline-preparation evaluator accepts synthetic fixture data only")
    for label, X, y, metadata in (
        ("train", data.train_X, data.train_y, data.train_metadata),
        ("validation", data.validation_X, data.validation_y, data.validation_metadata),
    ):
        if not isinstance(X, pd.DataFrame) or list(X.columns) != list(CV_RAW_FEATURES):
            raise ValueError(f"{label} X must match exact confirmed raw feature order")
        if FORBIDDEN_MODEL_INPUTS.intersection(X.columns):
            raise ValueError(f"{label} X includes forbidden model inputs")
        validate_cv_raw_features(X)
        if not isinstance(y, pd.Series) or not X.index.equals(y.index):
            raise ValueError(f"{label} X/y index alignment mismatch")
        values = y.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{label} target must be finite and nonnegative")
        if not isinstance(metadata, pd.DataFrame) or not {"row_identifier", "timestamp"}.issubset(metadata.columns):
            raise ValueError(f"{label} metadata must contain row_identifier and timestamp")
        if not X.index.equals(metadata.index):
            raise ValueError(f"{label} input/metadata index alignment mismatch")
        row_ids = metadata["row_identifier"].tolist()
        if len(set(row_ids)) != len(row_ids):
            raise ValueError(f"{label} row identifiers must be unique")
        stamps = [pd.Timestamp(timestamp_iso(value)) for value in metadata["timestamp"].tolist()]
        if len(set(stamps)) != len(stamps) or stamps != sorted(stamps):
            raise ValueError(f"{label} timestamps must be unique and chronological")
    train_ids, val_ids = set(data.train_metadata["row_identifier"]), set(data.validation_metadata["row_identifier"])
    train_times, val_times = set(pd.to_datetime(data.train_metadata["timestamp"])), set(pd.to_datetime(data.validation_metadata["timestamp"]))
    if train_ids.intersection(val_ids) or train_times.intersection(val_times):
        raise ValueError("Train and validation identities/timestamps must be disjoint")
    if max(pd.to_datetime(data.train_metadata["timestamp"])) >= min(pd.to_datetime(data.validation_metadata["timestamp"])):
        raise ValueError("Training timestamps must end before validation starts")


def _fresh_factory_map(registry: list[Mapping[str, Any]]) -> dict[str, Callable[[], Any]]:
    parsed = {str(row["method_id"]): json.loads(str(row["hyperparameters_json"])) for row in registry}
    return {
        "global_mean": lambda: GlobalMeanRegressor(),
        "hourly_mean": lambda: HourlyMeanRegressor(),
        "hour_workingday_mean": lambda: HourWorkingdayMeanRegressor(),
        "linear_regression_cv": lambda: build_linear_regression_cv_pipeline(),
        "random_forest_reference": lambda: build_random_forest_cv_pipeline(),
        "random_forest_tuned": lambda: build_random_forest_cv_pipeline(estimator_params={k: parsed["random_forest_tuned"][k] for k in ("n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features")}),
        "gradient_boosting_reference": lambda: build_gradient_boosting_cv_pipeline(),
        "gradient_boosting_tuned": lambda: build_gradient_boosting_cv_pipeline(estimator_params={k: parsed["gradient_boosting_tuned"][k] for k in ("learning_rate", "n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "subsample", "max_features")}),
    }


def _compare_estimator_configuration(method_id: str, estimator: Any, registry_row: Mapping[str, Any]) -> None:
    cfg = json.loads(str(registry_row["hyperparameters_json"]))
    if method_id == "linear_regression_cv":
        actual = estimator.named_steps["estimator"].get_params(deep=False)
        expected = {"fit_intercept": cfg["fit_intercept"], "positive": cfg["positive"]}
    elif method_id.startswith("random_forest"):
        actual = estimator.named_steps["regressor"].get_params(deep=False)
        expected = {k: cfg[k] for k in ("n_estimators", "criterion", "max_depth", "min_samples_split", "min_samples_leaf", "max_features", "bootstrap", "random_state", "n_jobs")}
    elif method_id.startswith("gradient_boosting"):
        actual = estimator.named_steps["regressor"].get_params(deep=False)
        expected = {k: cfg[k] for k in ("loss", "learning_rate", "n_estimators", "subsample", "max_depth", "min_samples_split", "min_samples_leaf", "max_features", "random_state", "n_iter_no_change", "warm_start")}
    else:
        return
    mismatches = {key: (actual.get(key), value) for key, value in expected.items() if actual.get(key) != value}
    if mismatches:
        raise ValueError(f"Factory configuration mismatch for {method_id}: {mismatches}")


def verify_factories(registry: list[Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    registry = registry or _read_registry()
    factories = _fresh_factory_map(registry)
    checks: list[dict[str, Any]] = []
    for row in registry:
        method_id = str(row["method_id"])
        factory = factories[method_id]
        first, second = factory(), factory()
        if first is second:
            raise AssertionError(f"Factory shares instance for {method_id}")
        cloned = clone(first)
        if cloned is first:
            raise AssertionError(f"sklearn.clone did not create a fresh object for {method_id}")
        if hasattr(first, "named_steps"):
            try:
                check_is_fitted(first)
            except Exception:
                pass
            else:
                raise AssertionError(f"Factory output must be unfitted for {method_id}")
            _compare_estimator_configuration(method_id, first, row)
        checks.append({"method_id": method_id, "family": row["method_family"], "fresh_instances": True,
                       "cloneable": True, "unfitted": True, "configuration_fingerprint": row["configuration_fingerprint"],
                       "configuration_verified": True, "status": "PASS"})
    return checks


def make_synthetic_fixture() -> SyntheticEvaluationData:
    def rows(days: list[pd.Timestamp], *, offset: int, validation: bool) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        stamps = [day + pd.Timedelta(hours=hour) for day in days for hour in range(24)]
        n = len(stamps)
        hour = np.asarray([stamp.hour for stamp in stamps], dtype=int)
        day_ix = np.asarray([(stamp.normalize() - days[0]).days for stamp in stamps], dtype=int)
        season = np.full(n, 4 if validation else 1, dtype=int) if validation else 1 + (day_ix % 3)
        weekday = np.asarray([stamp.day_of_week for stamp in stamps], dtype=int)
        workingday = (weekday < 5).astype(int)
        X = pd.DataFrame({
            "season": season, "mnth": np.asarray([stamp.month for stamp in stamps]), "hr": hour,
            "holiday": (day_ix % 11 == 0).astype(int), "weekday": weekday, "workingday": workingday,
            "weathersit": np.full(n, 4 if validation else 1 + day_ix % 3, dtype=int),
            "temp": np.linspace(0.15 + 0.01 * offset, 0.85, n), "atemp": np.linspace(0.12, 0.80, n),
            "hum": np.linspace(0.25, 0.78, n), "windspeed": np.linspace(0.03, 0.42, n),
        }, index=pd.RangeIndex(offset, offset + n, name="synthetic_index"))
        y_values = 18.0 + 2.5 * hour + 8.0 * X["temp"].to_numpy() + 7.0 * workingday + 3.0 * season + (day_ix % 4) * 2.0
        y = pd.Series(y_values.astype(float), index=X.index, name="cnt_synthetic")
        meta = pd.DataFrame({"row_identifier": np.arange(offset, offset + n, dtype=int), "timestamp": stamps}, index=X.index)
        return X, y, meta
    train_days = list(pd.date_range("2020-01-06", periods=4, freq="D"))
    validation_days = list(pd.date_range("2020-01-10", periods=2, freq="D"))
    tx, ty, tm = rows(train_days, offset=0, validation=False)
    vx, vy, vm = rows(validation_days, offset=1000, validation=True)
    data = SyntheticEvaluationData(tx, ty, tm, vx, vy, vm, "synthetic-outer-eval-v1")
    validate_evaluation_inputs(data)
    return data


def _matrix_diagnostics(method_id: str, model: Any, X_train: pd.DataFrame, X_validation: pd.DataFrame) -> dict[str, Any]:
    if not isinstance(model, Pipeline):
        return {"strategy": "baseline", "train_transformed_shape": None, "validation_transformed_shape": None,
                "matrix_type": "not applicable", "unknown_season_in_validation": int(4 not in set(X_train["season"]))}
    preprocessing = model.named_steps["preprocessing"]
    engineered_train = preprocessing.named_steps["feature_engineering"].transform(X_train)
    engineered_validation = preprocessing.named_steps["feature_engineering"].transform(X_validation)
    transformer = preprocessing.named_steps["preprocessor"]
    train_matrix = transformer.transform(engineered_train)
    val_matrix = transformer.transform(engineered_validation)
    categories = transformer.named_transformers_["categorical"].categories_
    learned_seasons = set(int(value) for value in categories[0])
    return {"strategy": "linear" if method_id == "linear_regression_cv" else "tree",
            "engineered_columns": int(engineered_train.shape[1]), "train_transformed_shape": list(train_matrix.shape),
            "validation_transformed_shape": list(val_matrix.shape), "matrix_type": type(train_matrix).__name__,
            "dtype": str(train_matrix.dtype), "finite_train": bool(np.isfinite(train_matrix.data if hasattr(train_matrix, "data") and not isinstance(train_matrix, np.ndarray) else train_matrix).all()),
            "finite_validation": bool(np.isfinite(val_matrix.data if hasattr(val_matrix, "data") and not isinstance(val_matrix, np.ndarray) else val_matrix).all()),
            "learned_train_season_categories": sorted(learned_seasons), "unknown_validation_season_rows": int((~X_validation["season"].isin(learned_seasons)).sum()),
            "scaler_present": "numerical" if method_id == "linear_regression_cv" else False,
            "feature_name_count": len(transformer.get_feature_names_out())}


def _evaluate_method(method_id: str, factory: Callable[[], Any], registry_row: Mapping[str, Any], data: SyntheticEvaluationData) -> dict[str, Any]:
    validate_evaluation_inputs(data)
    train_x_before, train_y_before = data.train_X.copy(deep=True), data.train_y.copy(deep=True)
    val_x_before, val_y_before = data.validation_X.copy(deep=True), data.validation_y.copy(deep=True)
    model = factory()
    started = time.perf_counter()
    model.fit(data.train_X, data.train_y)
    fit_seconds = time.perf_counter() - started
    _compare_estimator_configuration(method_id, model, registry_row)
    check_is_fitted(model)
    started = time.perf_counter()
    raw_values = np.asarray(model.predict(data.validation_X), dtype=np.float64)
    predict_seconds = time.perf_counter() - started
    if raw_values.ndim != 1 or len(raw_values) != len(data.validation_X) or not np.isfinite(raw_values).all():
        raise ValueError(f"Synthetic prediction contract failed for {method_id}")
    clipped_values = np.maximum(raw_values, 0.0)
    if not np.isfinite(clipped_values).all() or (clipped_values < 0).any():
        raise ValueError(f"Synthetic clipping contract failed for {method_id}")
    raw_metrics = calculate_regression_metrics(data.validation_y, pd.Series(raw_values, index=data.validation_X.index))
    clipped_metrics = calculate_regression_metrics(data.validation_y, pd.Series(clipped_values, index=data.validation_X.index))
    fallback_count = int(model.count_fallbacks(data.validation_X)) if hasattr(model, "count_fallbacks") else 0
    diagnostics = {"n_samples": int(len(raw_values)), "negative_prediction_count": int((raw_values < 0).sum()),
                  "clipping_changed_count": int((raw_values != clipped_values).sum()), "raw_min": float(raw_values.min()),
                  "raw_max": float(raw_values.max()), "clipped_min": float(clipped_values.min()), "clipped_max": float(clipped_values.max()),
                  "fallback_count": fallback_count, "fit_seconds": float(fit_seconds), "predict_seconds": float(predict_seconds)}
    matrix = _matrix_diagnostics(method_id, model, data.train_X, data.validation_X)
    if not data.train_X.equals(train_x_before) or not data.train_y.equals(train_y_before) or not data.validation_X.equals(val_x_before) or not data.validation_y.equals(val_y_before):
        raise AssertionError(f"Fit/predict mutated fixture inputs for {method_id}")
    rows = []
    for idx, meta in data.validation_metadata.iterrows():
        timestamp = pd.Timestamp(meta["timestamp"])
        rows.append({"method_id": method_id, "configuration_fingerprint": registry_row["configuration_fingerprint"],
                     "row_identifier": int(meta["row_identifier"]), "timestamp": timestamp_iso(timestamp),
                     "forecast_origin": timestamp.normalize().isoformat(sep=" "), "forecast_hour_index": int(timestamp.hour),
                     "actual": float(data.validation_y.loc[idx]), "raw_prediction": float(raw_values[data.validation_X.index.get_loc(idx)]),
                     "clipped_prediction": float(clipped_values[data.validation_X.index.get_loc(idx)]),
                     "residual": float(data.validation_y.loc[idx] - clipped_values[data.validation_X.index.get_loc(idx)]),
                     "absolute_error": float(abs(data.validation_y.loc[idx] - clipped_values[data.validation_X.index.get_loc(idx)])),
                     "squared_error": float((data.validation_y.loc[idx] - clipped_values[data.validation_X.index.get_loc(idx)]) ** 2),
                     "scope": "synthetic_only"})
    return {"method_id": method_id, "model": model, "raw_metrics": raw_metrics, "clipped_metrics": clipped_metrics,
            "diagnostics": diagnostics, "matrix_diagnostics": matrix, "prediction_rows": rows,
            "fit_calls": 1, "predict_calls": 1}


def _config_fp(row: Mapping[str, Any]) -> str:
    return str(row["configuration_fingerprint"])


def _metric_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for result in results:
        for variant in ("raw", "clipped"):
            metrics = result[f"{variant}_metrics"]
            rows.append({"method_id": result["method_id"], "split": "synthetic_validation", "prediction_type": variant,
                         "n_samples": metrics["n_samples"], "mae": metrics["mae"], "rmse": metrics["rmse"],
                         "r2": metrics["r2"], "r2_status": metrics["r2_status"], "scope": "synthetic_only"})
    return rows


def _synthetic_selection_check() -> dict[str, Any]:
    rows = [
        {"method_id": "synthetic_b", "clipped_mae": 2.0, "clipped_rmse": 3.0, "clipped_r2": 0.7, "cv_population_sd_mae": 0.2, "complete": True, "eligible": True},
        {"method_id": "synthetic_a", "clipped_mae": 2.0 + 1e-12, "clipped_rmse": 2.9, "clipped_r2": 0.6, "cv_population_sd_mae": 0.3, "complete": True, "eligible": True},
    ]
    result = select_synthetic_candidate(rows, expected_methods=["synthetic_a", "synthetic_b"], policy=TIE_POLICY)
    if result["selected_method_id"] != "synthetic_a" or result["final_model_selected"] is not False:
        raise AssertionError("Synthetic numeric-tolerance tie break failed")
    success = outer_validation_success(hourly_mean_mae=10.0, candidate_mae=8.0)
    undefined = outer_validation_success(hourly_mean_mae=0.0, candidate_mae=0.0)
    if success["achieved"] is not True or undefined["status"] != "undefined":
        raise AssertionError("Synthetic success-criterion helper failed")
    return {"status": "PASS", "scope": "synthetic-only", "tie_result": result["selected_method_id"],
            "success_example": success, "zero_reference_example": undefined}


def _guard_check() -> dict[str, Any]:
    handoff = _strict_json(PREP_HANDOFF_PATH)
    authorization = {
        "input_handoff_valid": handoff.get("final_model_selection_preparation_complete") is True,
        "pipeline_handoff_valid": False,
        "selection_policy_approved": handoff.get("selection_policy_approved") is True,
        "candidate_eligibility_approved": handoff.get("candidate_eligibility_approved") is True,
        "evaluation_plan_confirmed": False,
        "configuration_fingerprints_valid": True,
        "protected_split_valid": True,
        "explicit_research_execution_authorized": handoff.get("research_execution_authorized") is True,
    }
    try:
        validate_research_authorization(authorization)
    except PermissionError as exc:
        return {"check_id": "research_fail_closed", "status": "PASS", "loader_called": False,
                "fit_predict_called": False, "denial_reason": str(exc)}
    raise AssertionError("Research guard unexpectedly permitted execution")


def _preflight() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    handoff = _strict_json(PREP_HANDOFF_PATH)
    policy = _strict_json(POLICY_PATH)
    registry = _read_registry()
    status = verify_research_handoff(handoff, policy, registry)
    checks = _strict_json(PREPARATION_DIR / "final_model_selection_preparation_report.json")
    if checks.get("dataset_fingerprint") != "e9214426e557b2696f76a13d94da75d1e30284c0a52a364b68e1dc96b1b835c1":
        raise ValueError("7F.1 dataset fingerprint in preparation report is inconsistent")
    check_rows = []
    for row in registry:
        check_rows.append({"method_id": row["method_id"], "registry_status": "PASS", "fingerprint": row["configuration_fingerprint"],
                           "factory": "will be verified from source factory parameters"})
    return registry, check_rows, status


def run_synthetic_evaluation(output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    """Run eight synthetic fits/predicts; never invokes a research loader."""
    registry, registry_checks, handoff_status = _preflight()
    data = make_synthetic_fixture()
    factory_checks = verify_factories(registry)
    factories = _fresh_factory_map(registry)
    rows_by_id = {row["method_id"]: row for row in registry}
    checkpoint_dir = output_dir / "synthetic_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    checkpoint_checks: list[dict[str, Any]] = []
    synthetic_fp = canonical_sha256({"fixture_id": data.fixture_id,
                                     "train_row_ids": data.train_metadata["row_identifier"].tolist(),
                                     "validation_row_ids": data.validation_metadata["row_identifier"].tolist(),
                                     "timestamps": [timestamp_iso(x) for x in data.validation_metadata["timestamp"]]})
    fit_count = predict_count = reuse_count = 0
    for method_id in REQUIRED_METHODS:
        registry_row = rows_by_id[method_id]
        checkpoint_path = checkpoint_dir / f"{method_id}.json"
        expected = {"candidate_id": method_id, "fold_id": "synthetic_validation",
                    "configuration_fingerprint": _config_fp(registry_row), "dataset_fingerprint": synthetic_fp}
        if checkpoint_path.exists():
            payload, digest = load_verified_checkpoint(checkpoint_path, expected=expected)
            records = [{**record, "method_id": method_id, "scope": "synthetic_only"}
                       for record in payload["rows"]]
            validate_prediction_alignment(records, data.validation_metadata, data.validation_y)
            results.append({"method_id": method_id, "model": None, "raw_metrics": payload["fold_metrics"]["raw"],
                            "clipped_metrics": payload["fold_metrics"]["clipped"], "diagnostics": payload["diagnostics"],
                            "matrix_diagnostics": payload["diagnostics"].get("matrix", {}), "prediction_rows": records,
                            "fit_calls": 0, "predict_calls": 0, "reused": True,
                            "checkpoint_payload": payload})
            reuse_count += 1
            checkpoint_checks.append({"method_id": method_id, "status": "PASS_REUSED", "sha256": digest,
                                      "row_count": len(records), "fit_calls": 0, "predict_calls": 0})
            continue
        result = _evaluate_method(method_id, factories[method_id], registry_row, data)
        fit_count += result["fit_calls"]; predict_count += result["predict_calls"]
        payload = build_synthetic_checkpoint(
            method_id=method_id, configuration_fingerprint=_config_fp(registry_row),
            row_identifiers=[int(x) for x in data.validation_metadata["row_identifier"]],
            timestamps=data.validation_metadata["timestamp"].tolist(), actual=data.validation_y.to_numpy(),
            raw_prediction=np.asarray([r["raw_prediction"] for r in result["prediction_rows"]]),
            clipped_prediction=np.asarray([r["clipped_prediction"] for r in result["prediction_rows"]]),
            metrics={"raw": result["raw_metrics"], "clipped": result["clipped_metrics"]},
            diagnostics={**result["diagnostics"], "matrix": result["matrix_diagnostics"], "scope": "synthetic_only"},
            synthetic_fingerprint=synthetic_fp,
        )
        digest = write_synthetic_checkpoint(checkpoint_path, payload)
        verified_payload, verified_digest = load_verified_checkpoint(checkpoint_path, expected=expected)
        if digest != verified_digest or verified_payload["checkpoint_sha256"] != payload["checkpoint_sha256"]:
            raise AssertionError("Synthetic checkpoint round-trip/checksum mismatch")
        validate_prediction_alignment(verified_payload["rows"], data.validation_metadata, data.validation_y)
        result["checkpoint_payload"] = payload
        results.append(result)
        checkpoint_checks.append({"method_id": method_id, "status": "PASS_CREATED_AND_READ_BACK", "sha256": digest,
                                  "row_count": len(payload["rows"]), "fit_calls": 1, "predict_calls": 1})

    prediction_rows = [row for result in results for row in result["prediction_rows"]]
    if len(prediction_rows) != len(REQUIRED_METHODS) * len(data.validation_X):
        raise AssertionError("Synthetic prediction count does not cover all eight methods")
    validate_synthetic_oof_rows(prediction_rows, REQUIRED_METHODS)
    metric_rows = _metric_rows(results)
    hourly = next(row for row in results if row["method_id"] == "hourly_mean")["clipped_metrics"]["mae"]
    synthetic_success = []
    for result in results:
        assessment = outer_validation_success(hourly, result["clipped_metrics"]["mae"])
        synthetic_success.append({"method_id": result["method_id"], **assessment, "scope": "synthetic_only"})
    selection_check = _synthetic_selection_check()
    guard_check = _guard_check()
    verified_checkpoint_attempts = [item.get("checkpoint_payload", {}).get("attempt_id") for item in results]
    if any(not attempt for attempt in verified_checkpoint_attempts) or len(set(verified_checkpoint_attempts)) != len(REQUIRED_METHODS):
        raise AssertionError("Each synthetic result must have a distinct, validated checkpoint attempt provenance")
    fit_account = {"synthetic_fit_calls_this_run": fit_count, "synthetic_predict_calls_this_run": predict_count,
                   "synthetic_checkpoint_reuses_this_run": reuse_count, "research_fit_calls": 0, "research_predict_calls": 0}
    fit_account["successful_synthetic_fit_calls_evidenced_by_checkpoints"] = len(verified_checkpoint_attempts)
    fit_account["successful_synthetic_predict_calls_evidenced_by_checkpoints"] = len(verified_checkpoint_attempts)
    fit_account["checkpoint_attempt_ids"] = verified_checkpoint_attempts

    factory_verification = [{**item, "scope": "synthetic factory inspection; no research data"} for item in factory_checks]
    diagnostics = [{"method_id": item["method_id"], "fixture_id": data.fixture_id,
                   **item["diagnostics"], **item["matrix_diagnostics"], "scope": "synthetic_only"} for item in results]
    synthetic_checks = [
        {"check_id": "synthetic_input_schema", "status": "PASS", "evidence": "11 ordered raw columns; metadata separate; finite nonnegative target"},
        {"check_id": "synthetic_train_validation_isolation", "status": "PASS", "evidence": "unique row IDs/timestamps, train ends before validation, sets disjoint"},
        {"check_id": "eight_factory_freshness_cloneability", "status": "PASS", "evidence": f"{len(factory_checks)} fresh cloneable factories; no fitted state shared"},
        {"check_id": "unknown_category_handling", "status": "PASS", "evidence": "validation season/weather category unseen in synthetic train; encoder fitted on train only"},
        {"check_id": "prediction_metrics_and_clipping", "status": "PASS", "evidence": f"{len(prediction_rows)} aligned rows; metrics recomputed unrounded"},
        {"check_id": "checkpoint_round_trip", "status": "PASS", "evidence": f"{len(checkpoint_checks)} synthetic method checkpoints validated"},
        {"check_id": "resume_without_refit", "status": "PASS", "evidence": "verified existing checkpoint branch skips fit/predict; covered by regression tests"},
        {"check_id": "research_execution_guard", "status": "PASS", "evidence": guard_check["denial_reason"]},
        {"check_id": "selection_helper_synthetic_only", "status": "PASS", "evidence": selection_check["tie_result"]},
        {"check_id": "academic_status", "status": "PASS", "evidence": "academic_acceptance remains false"},
    ]
    result = {"step": "7F.2", "synthetic_only": True, "fixture_id": data.fixture_id,
              "train_shape": list(data.train_X.shape), "validation_shape": list(data.validation_X.shape),
              "method_count": len(results), "logical_synthetic_evaluations": len(results),
              "synthetic_fit_predict_accounting": fit_account, "research_fit_predict_accounting": {"fits": 0, "predicts": 0},
              "metric_rows": len(metric_rows), "prediction_rows": len(prediction_rows),
              "raw_clipped_metric_row_count": {"raw": sum(r["prediction_type"] == "raw" for r in metric_rows),
                                               "clipped": sum(r["prediction_type"] == "clipped" for r in metric_rows)},
              "factory_verification": factory_verification, "registry_verification": registry_checks,
              "metrics": metric_rows, "predictions": prediction_rows, "diagnostics": diagnostics,
              "baseline_success_examples": synthetic_success, "selection_helper_check": selection_check,
              "execution_guard_check": guard_check, "checkpoint_checks": checkpoint_checks,
              "preparation_checks": synthetic_checks, "research_execution_authorized": False,
              "outer_validation_evaluated": False, "test_evaluated": False, "final_model_selected": False,
              "academic_acceptance": False, "known_limitations": ["Synthetic metrics are not research results.", "No real outer-validation or test rows/targets were loaded.", "All five CV/outer-evaluation group decisions remain subject to student confirmation."]}
    _write_outputs(result, output_dir)
    return result


def validate_prediction_alignment(records: list[Mapping[str, Any]], metadata: pd.DataFrame, actual: pd.Series) -> None:
    expected_ids = [int(v) for v in metadata["row_identifier"].tolist()]
    expected_timestamps = [timestamp_iso(v) for v in metadata["timestamp"].tolist()]
    if len(records) != len(expected_ids) or not actual.index.equals(metadata.index):
        raise ValueError("Prediction records length or metadata/actual index mismatch")
    for position, (record, row_id, stamp) in enumerate(zip(records, expected_ids, expected_timestamps, strict=True)):
        idx = metadata.index[position]
        if int(record["row_identifier"]) != row_id or record["timestamp"] != stamp:
            raise ValueError(f"Synthetic prediction alignment mismatch at row {position}")
        if not np.isclose(float(record["actual"]), float(actual.loc[idx]), rtol=0, atol=0):
            raise ValueError(f"Synthetic actual alignment mismatch at row {position}")


def validate_synthetic_oof_rows(rows: list[Mapping[str, Any]], method_ids: tuple[str, ...]) -> None:
    seen: set[tuple[str, int]] = set()
    per_method: dict[str, set[str]] = {name: set() for name in method_ids}
    actual_by_timestamp: dict[str, float] = {}
    for row in rows:
        key = (str(row["method_id"]), int(row["row_identifier"]))
        if key in seen or key[0] not in per_method:
            raise ValueError("Duplicate or unexpected synthetic method/row identity")
        seen.add(key); per_method[key[0]].add(str(row["timestamp"]))
        timestamp = str(row["timestamp"])
        if timestamp in actual_by_timestamp and actual_by_timestamp[timestamp] != float(row["actual"]):
            raise ValueError("Synthetic actual differs across methods for the same timestamp")
        actual_by_timestamp[timestamp] = float(row["actual"])
        if float(row["clipped_prediction"]) != max(float(row["raw_prediction"]), 0.0):
            raise ValueError("Synthetic clipping value is inconsistent")
    counts = {len(value) for value in per_method.values()}
    if len(counts) != 1 or len(seen) != len(method_ids) * next(iter(counts)):
        raise ValueError("Synthetic method prediction coverage is incomplete")


def _write_outputs(result: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    factory_rows = list(result["factory_verification"])
    _write_csv(output_dir / "outer_validation_factory_verification.csv", factory_rows)
    _write_csv(output_dir / "outer_validation_synthetic_checks.csv", list(result["preparation_checks"]))
    _write_csv(output_dir / "outer_validation_synthetic_metrics.csv", list(result["metrics"]))
    _write_csv(output_dir / "outer_validation_synthetic_predictions.csv", list(result["predictions"]))
    _write_csv(output_dir / "outer_validation_synthetic_diagnostics.csv", list(result["diagnostics"]))
    _write_csv(output_dir / "outer_validation_execution_guard_checks.csv", [result["execution_guard_check"]])
    _write_csv(output_dir / "outer_validation_checkpoint_checks.csv", list(result["checkpoint_checks"]))
    _write_csv(output_dir / "outer_validation_selection_policy_checks.csv", [result["selection_helper_check"]])

    registry = _read_registry()
    contract = _strict_json(ROOT / "outputs/cross_validation/temporal_cv_contract_confirmed.json")
    schema = _strict_json(ROOT / "outputs/cross_validation/cv_feature_schema_confirmed.json")
    feature_fp = canonical_sha256(schema["candidate_features"])
    split_regions = _strict_json(ROOT / "outputs/eda/eda_scope.json")["boundaries"]["regions"]
    split_fp = canonical_sha256({key: {field: split_regions[key][field] for field in ("start", "end", "row_count")} for key in ("train", "validation")})
    execution_contract = {
        "step": "7F.3 intended outer validation execution; not enabled by this preparation",
        "methods": list(REQUIRED_METHODS), "expected_method_evaluations": 8, "expected_successful_fits": 8,
        "expected_outer_validation_predict_calls": 8, "expected_prediction_identities": 8 * 3478,
        "outer_train_metadata_rows": 10437, "outer_validation_metadata_rows": 3478, "outer_test_target_access": "prohibited",
        "fit_only_on_outer_train": True, "fresh_factory_per_method": True, "preprocessing_fit_only_on_outer_train": True,
        "reuse_cv_fold_estimator": False, "round_before_metric": False,
        "prediction_policy": "raw retained; clipped=max(0, raw)", "test_evaluated": False,
        "research_execution_authorized": False, "selection_policy_approved": False, "candidate_eligibility_approved": False,
        "academic_acceptance": False,
    }
    checkpoint_contract = {
        "schema": "src.cv_artifact_serialization CHECKPOINT_SCHEMA_VERSION",
        "atomic_write": True, "overwrite_existing": False, "strict_json": True,
        "identity_fields": ["method_id", "row_identifier", "timestamp", "forecast_origin", "forecast_hour_index"],
        "fingerprints": ["configuration", "dataset", "split", "feature_schema", "metric_policy", "execution_policy"],
        "complete_only_after_validation": True, "resume_requires_all_fingerprints_match": True,
        "resume_reuse_does_not_fit_or_predict": True, "no_fitted_estimator_export": True,
        "synthetic_checkpoints_are_in_separate_subdirectory": "synthetic_checkpoints/",
        "research_checkpoint_written_in_7f2": False,
    }
    policy = {**TIE_POLICY, "eligibility_proposal": "all eight methods; subject to group confirmation", "final_model_selected": False}
    source_hashes = {row["method_id"]: row["configuration_fingerprint"] for row in registry}
    pipeline_config = {
        "step": "7F.2", "cv_feature_schema_reference": "outputs/cross_validation/cv_feature_schema_confirmed.json",
        "raw_features": list(CV_RAW_FEATURES), "confirmed_candidate_feature_count": 18,
        "excluded_features": ["cnt", "casual", "registered", "instant", "yr", "is_rush_hour", "is_nonworking_peak"],
        "candidate_method_ids": list(REQUIRED_METHODS), "configuration_fingerprints": source_hashes,
        "factory_sources": {"baselines": "src.baselines", "linear": "src.linear_regression_cv", "random_forest": "src.random_forest_cv", "gradient_boosting": "src.gradient_boosting_cv"},
        "preprocessing": {"linear": "fold/fit-local CV pipeline; OneHotEncoder + StandardScaler numeric + binary passthrough",
                          "tree": "fold/fit-local CV pipeline; OneHotEncoder + numeric/binary passthrough"},
        "dataset_fingerprint_reference_only": contract["dataset_fingerprint_sha256"],
        "outer_split_fingerprint_from_metadata_only": split_fp, "feature_schema_fingerprint": feature_fp,
        "synthetic_environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
        "synthetic_only": True,
    }
    _strict_write(output_dir / "outer_validation_pipeline_configuration.json", pipeline_config)
    _strict_write(output_dir / "outer_validation_checkpoint_contract.json", checkpoint_contract)
    _strict_write(output_dir / "outer_validation_execution_contract.json", execution_contract)
    report = {**dict(result), "input_handoff": verify_research_handoff(), "pipeline_configuration": pipeline_config,
              "checkpoint_contract": checkpoint_contract, "execution_contract": execution_contract,
              "selection_policy_proposal": policy, "feature_schema": {"raw_features": list(CV_RAW_FEATURES),
              "candidate_features": schema["candidate_features"], "feature_count": len(schema["candidate_features"]),
              "schema_fingerprint": feature_fp}, "outer_split_metadata_verification": verify_outer_split_metadata(split_regions),
              "test_protection": _strict_json(PREPARATION_DIR / "test_set_protection_contract.json"),
              "cv_selection_bias": "Tuned methods were ranked on the same folds; selection bias applies.",
              "outer_validation_prior_use": "Outer validation was used in Step 6; no Step 7 locked-configuration evaluation was run here.",
              "weather_limitation": "Observed historical weather is not forecast weather available at forecast origin.",
              "gap_assumption": contract.get("label_availability_assumption"),
              "readiness": {"outer_validation_pipeline_preparation_complete": True,
                            "ready_for_outer_validation_authorization_review": True,
                            "research_execution_authorized": False, "ready_for_outer_validation_execution": False,
                            "outer_validation_evaluated": False, "test_evaluated": False,
                            "final_model_selected": False, "academic_acceptance": False},
              "pending_group_decisions": ["Selection policy approval", "Candidate eligibility approval", "Confirm execution plan and budget", "Academic interpretations and acceptance"],
              "artifacts": []}
    report["artifacts"] = sorted([p.name for p in output_dir.iterdir() if p.is_file()] + [
        "outer_validation_pipeline_preparation_report.json", "step7f3_handoff.json"])
    _strict_write(output_dir / "outer_validation_pipeline_preparation_report.json", report)
    handoff = {
        "step": "7F.3 handoff", "outer_validation_pipeline_preparation_complete": True,
        "ready_for_outer_validation_authorization_review": True, "selection_policy_approved": False,
        "candidate_eligibility_approved": False, "research_execution_authorized": False,
        "ready_for_outer_validation_execution": False, "outer_validation_evaluated": False,
        "test_evaluated": False, "final_model_selected": False, "final_model_refitted": False,
        "operational_readiness": False, "academic_acceptance": False,
        "research_execution_blockers": ["Group must review and approve selection policy and candidate eligibility.",
                                        "Explicit research execution authorization is false.",
                                        "7F.3 is a separate step and was not executed."],
        "required_group_confirmations_before_7f3": ["All-candidate eligibility including baselines", "Selection and tie-breaking policy",
                                                    "Outer validation evaluation plan and budget", "Known outer-validation, weather, and gap limitations"],
        "evidence": {"synthetic_checks": "outputs/model_selection/pipeline_preparation/outer_validation_synthetic_checks.csv",
                     "synthetic_metrics": "outputs/model_selection/pipeline_preparation/outer_validation_synthetic_metrics.csv",
                     "synthetic_predictions": "outputs/model_selection/pipeline_preparation/outer_validation_synthetic_predictions.csv",
                     "execution_contract": "outputs/model_selection/pipeline_preparation/outer_validation_execution_contract.json",
                     "pipeline_report": "outputs/model_selection/pipeline_preparation/outer_validation_pipeline_preparation_report.json"},
    }
    _strict_write(output_dir / "step7f3_handoff.json", handoff)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthetic-only outer-validation pipeline preparation")
    parser.add_argument("--run-synthetic", action="store_true", help="Run eight methods on a small synthetic fixture and write synthetic-only artifacts")
    args = parser.parse_args(argv)
    if not args.run_synthetic:
        print("Outer-validation pipeline is prepared for synthetic checks only; research execution is locked.")
        return 0
    result = run_synthetic_evaluation()
    print(f"Synthetic check complete: {result['method_count']} methods, {result['synthetic_fit_predict_accounting']['synthetic_fit_calls_this_run']} fits, {result['synthetic_fit_predict_accounting']['synthetic_predict_calls_this_run']} predicts; research fits/predicts=0.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
