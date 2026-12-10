"""Synthetic-only preparation of the locked final-refit method pipeline.

This module intentionally has no research data loader or research execution
route. Every estimator operation requires an explicit synthetic-only scope.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.baselines import GlobalMeanRegressor, HourlyMeanRegressor, HourWorkingdayMeanRegressor
from src.cv_feature_engineering import CV_RAW_FEATURES, validate_cv_raw_features
from src.final_refit_protocol import inspect_tree_preprocessing_contract, validate_timestamp_identity
from src.random_forest_cv import build_random_forest_cv_pipeline
from src.random_forest_model import validate_random_forest_inputs

ROOT = Path(__file__).resolve().parents[1]
PREPARATION_DIR = ROOT / "outputs" / "final_evaluation" / "preparation"
LOCK_PATH = ROOT / "outputs" / "model_selection" / "final_selection" / "final_model_configuration_lock.json"
HANDOFF_PATH = PREPARATION_DIR / "step7g2_handoff.json"
PROTOCOL_PATH = PREPARATION_DIR / "final_refit_protocol_proposal.json"
FEATURE_CONTRACT_PATH = PREPARATION_DIR / "final_evaluation_feature_contract.json"
METHOD_IDS = ("global_mean", "hourly_mean", "hour_workingday_mean", "random_forest_reference")
FORBIDDEN_INPUTS = frozenset({"cnt", "casual", "registered", "instant", "yr", "timestamp", "dteday", "is_rush_hour", "is_nonworking_peak"})


def canonical_fingerprint(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    def reject(token: str) -> None:
        raise ValueError(f"Strict JSON rejected {token}")
    value = json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=reject)
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def verify_preconditions() -> dict[str, Any]:
    """Verify 7G.1 metadata, lock and derived preprocessing fingerprint only."""
    handoff = _read_json(HANDOFF_PATH)
    lock = _read_json(LOCK_PATH)
    proposal = _read_json(PROTOCOL_PATH)
    feature_contract = _read_json(FEATURE_CONTRACT_PATH)
    errors: list[str] = []
    if handoff.get("ready_for_final_refit_pipeline_preparation") is not True or handoff.get("ready_for_synthetic_testing") is not True:
        errors.append("7G.1 handoff does not allow pipeline preparation/synthetic checks")
    for field_name in ("research_execution_authorized", "final_refit_authorized", "test_evaluation_authorized", "ready_for_final_refit_execution", "ready_for_test_execution", "final_model_refitted", "test_evaluated", "academic_acceptance"):
        if handoff.get(field_name) is not False:
            errors.append(f"7G.1 handoff flag {field_name} must remain false")
    if lock.get("selected_method_id") != "random_forest_reference":
        errors.append("locked method changed")
    if proposal.get("configuration_fingerprint") != lock.get("configuration_fingerprint"):
        errors.append("proposal and lock configuration fingerprints differ")
    registry = {item.get("method_id"): item for item in proposal.get("method_registry", [])}
    if set(registry) != set(METHOD_IDS):
        errors.append("proposed method registry does not contain the exact four methods")
    if registry.get("random_forest_reference", {}).get("configuration_fingerprint") != lock.get("configuration_fingerprint"):
        errors.append("registry RF configuration fingerprint differs from lock")
    if registry.get("random_forest_reference", {}).get("feature_schema_fingerprint") != lock.get("feature_schema_fingerprint"):
        errors.append("registry feature schema fingerprint differs from lock")
    if lock.get("estimator_configuration", {}).get("estimator") != "RandomForestRegressor":
        errors.append("locked estimator family is not RandomForestRegressor")
    preprocessor = inspect_tree_preprocessing_contract()
    locked_preproc_fp = feature_contract.get("preprocessing", {}).get("fingerprint")
    if preprocessor["fingerprint"] != locked_preproc_fp:
        errors.append("actual tree preprocessing fingerprint changed since 7G.1")
    if preprocessor["fingerprint"] != proposal.get("preprocessing_contract", {}).get("fingerprint"):
        errors.append("preprocessing fingerprint does not match proposal")
    if errors:
        raise ValueError("7G.1 precondition failure: " + "; ".join(errors))
    return {
        "selected_method_id": lock["selected_method_id"],
        "configuration": lock["estimator_configuration"],
        "configuration_fingerprint": lock["configuration_fingerprint"],
        "feature_schema_fingerprint": lock["feature_schema_fingerprint"],
        "preprocessing_fingerprint": preprocessor["fingerprint"],
        "metric_policy_fingerprint": lock["metric_policy_fingerprint"],
        "dataset_fingerprint": lock["dataset_fingerprint"],
        "temporal_split_fingerprint": lock["temporal_split_fingerprint"],
        "method_registry": registry,
        "protocol_confirmation_pending": handoff.get("protocol_confirmation_pending") is True,
        "research_execution_authorized": False,
        "final_refit_authorized": False,
        "test_evaluation_authorized": False,
        "academic_acceptance": False,
        "preprocessing_fingerprint_provenance": preprocessor,
    }


def build_final_random_forest_pipeline(context: dict[str, Any] | None = None) -> Pipeline:
    """Create a fresh, unfitted clone of the already-locked CV RF pipeline."""
    verified = context or verify_preconditions()
    pipeline = build_random_forest_cv_pipeline()
    actual = pipeline.named_steps["regressor"].get_params(deep=False)
    locked = dict(verified["configuration"])
    locked.pop("estimator", None)
    actual_locked = {key: actual[key] for key in locked}
    if actual_locked != locked:
        raise ValueError("Existing Random Forest CV factory differs from the exact configuration lock")
    if not isinstance(pipeline, Pipeline):
        raise TypeError("The final RF factory must return sklearn Pipeline")
    return pipeline


def clone_unfitted_pipeline(pipeline: Pipeline) -> Pipeline:
    """Clone an estimator and ensure fitted state is not carried across operations."""
    result = clone(pipeline)
    for step_name, estimator in result.steps:
        if hasattr(estimator, "n_features_in_") or any(name.endswith("_") for name in vars(estimator)):
            raise RuntimeError(f"Clone unexpectedly retained fitted attributes in step {step_name}")
    return result


def build_final_method(method_id: str, context: dict[str, Any] | None = None) -> Any:
    if method_id not in METHOD_IDS:
        raise ValueError(f"Unknown or unapproved synthetic method_id: {method_id}")
    if method_id == "global_mean":
        return GlobalMeanRegressor()
    if method_id == "hourly_mean":
        return HourlyMeanRegressor()
    if method_id == "hour_workingday_mean":
        return HourWorkingdayMeanRegressor()
    return build_final_random_forest_pipeline(context)


def create_synthetic_authorization(context: dict[str, Any]) -> dict[str, Any]:
    """Create a non-research, fixture-only authorization with bounded counters."""
    payload = {
        "authorization_scope": "synthetic_only",
        "research_execution_authorized": False,
        "final_refit_authorized": False,
        "test_evaluation_authorized": False,
        "synthetic_fit_authorized": True,
        "synthetic_predict_authorized": True,
        "synthetic_evaluation_authorized": True,
        "method_ids": list(METHOD_IDS),
        "configuration_fingerprint": context["configuration_fingerprint"],
        "feature_schema_fingerprint": context["feature_schema_fingerprint"],
        "preprocessing_fingerprint": context["preprocessing_fingerprint"],
        "budgets": {"fit_calls": 4, "prediction_calls": 4, "diagnostic_prediction_calls": 4, "evaluation_calls": 4},
        "retry_authorized": False,
    }
    return {**payload, "authorization_fingerprint": canonical_fingerprint(payload)}


def validate_synthetic_authorization(auth: dict[str, Any], operation: str, method_id: str | None = None, context: dict[str, Any] | None = None) -> None:
    if not isinstance(auth, dict) or auth.get("authorization_scope") != "synthetic_only":
        raise PermissionError("Only a synthetic_only authorization is accepted in 7G.2")
    for key in ("research_execution_authorized", "final_refit_authorized", "test_evaluation_authorized"):
        if auth.get(key) is not False:
            raise PermissionError(f"Synthetic authorization cannot set {key}=true")
    if auth.get("method_ids") != list(METHOD_IDS) or auth.get("retry_authorized") is not False:
        raise PermissionError("Synthetic authorization method set or retry policy mismatch")
    if auth.get("budgets") != {"fit_calls": 4, "prediction_calls": 4, "diagnostic_prediction_calls": 4, "evaluation_calls": 4}:
        raise PermissionError("Synthetic authorization budget mismatch")
    if any(auth.get(name) is not True for name in ("synthetic_fit_authorized", "synthetic_predict_authorized", "synthetic_evaluation_authorized")):
        raise PermissionError("Synthetic authorization operation flags are incomplete")
    fingerprint = auth.get("authorization_fingerprint")
    payload = {k: v for k, v in auth.items() if k != "authorization_fingerprint"}
    if fingerprint != canonical_fingerprint(payload):
        raise PermissionError("Synthetic authorization fingerprint mismatch")
    if method_id is not None and method_id not in auth.get("method_ids", []):
        raise PermissionError("Method is outside synthetic authorization")
    if context is not None:
        for key in ("configuration_fingerprint", "feature_schema_fingerprint", "preprocessing_fingerprint"):
            if auth.get(key) != context.get(key):
                raise PermissionError(f"Synthetic authorization {key} mismatch")
    allowed = {
        "fit": auth.get("synthetic_fit_authorized") is True,
        "predict": auth.get("synthetic_predict_authorized") is True,
        "diagnostic_predict": auth.get("synthetic_predict_authorized") is True,
        "evaluate": auth.get("synthetic_evaluation_authorized") is True,
        "persist": auth.get("authorization_scope") == "synthetic_only",
        "load": auth.get("authorization_scope") == "synthetic_only",
        "resume": auth.get("authorization_scope") == "synthetic_only",
    }
    if operation not in allowed or not allowed[operation]:
        raise PermissionError(f"Operation {operation!r} is not authorized for synthetic scope")


@dataclass
class SyntheticExecutionLedger:
    """Count synthetic physical calls, logical operations, attempts and reuse."""
    auth: dict[str, Any]
    physical_fit_calls: int = 0
    physical_predict_calls: int = 0
    diagnostic_predict_calls: int = 0
    evaluation_operations: int = 0
    logical_fit_operations: set[str] = field(default_factory=set)
    logical_predict_operations: set[str] = field(default_factory=set)
    failed_attempts: int = 0
    resume_reuses: int = 0
    attempts: list[dict[str, Any]] = field(default_factory=list)

    def begin(self, operation: str, method_id: str, *, diagnostic: bool = False) -> int:
        validate_synthetic_authorization(self.auth, operation, method_id)
        budgets = self.auth["budgets"]
        if operation == "fit":
            if method_id in self.logical_fit_operations:
                raise PermissionError(f"Logical fit operation already started for {method_id}; retry is not authorized")
            if self.physical_fit_calls >= budgets["fit_calls"]:
                raise PermissionError("Synthetic fit budget exhausted; no retry is authorized")
            self.physical_fit_calls += 1
            self.logical_fit_operations.add(method_id)
        elif operation in {"predict", "diagnostic_predict"}:
            if diagnostic:
                if method_id in {item.get("method_id") for item in self.attempts if item.get("operation") == "diagnostic_predict"}:
                    raise PermissionError(f"Diagnostic prediction already started for {method_id}")
                if self.diagnostic_predict_calls >= budgets["diagnostic_prediction_calls"]:
                    raise PermissionError("Synthetic diagnostic prediction budget exhausted")
                self.diagnostic_predict_calls += 1
            else:
                if method_id in self.logical_predict_operations:
                    raise PermissionError(f"Logical prediction operation already started for {method_id}; retry is not authorized")
                if self.physical_predict_calls >= budgets["prediction_calls"]:
                    raise PermissionError("Synthetic prediction budget exhausted; no retry is authorized")
                self.physical_predict_calls += 1
                self.logical_predict_operations.add(method_id)
        elif operation == "evaluate":
            if self.evaluation_operations >= budgets["evaluation_calls"]:
                raise PermissionError("Synthetic evaluation operation budget exhausted")
            self.evaluation_operations += 1
        attempt = len(self.attempts) + 1
        self.attempts.append({"attempt_number": attempt, "operation": operation, "method_id": method_id, "scope": "synthetic", "status": "STARTED", "diagnostic": diagnostic})
        return attempt

    def finish(self, attempt_number: int, *, success: bool, detail: str | None = None) -> None:
        item = self.attempts[attempt_number - 1]
        item["status"] = "COMPLETE" if success else "FAILED"
        if detail:
            item["detail"] = detail
        if not success:
            self.failed_attempts += 1

    def record_reuse(self, operation: str, method_id: str, checkpoint_sha256: str) -> None:
        self.resume_reuses += 1
        self.attempts.append({"attempt_number": len(self.attempts) + 1, "operation": operation, "method_id": method_id, "scope": "synthetic", "status": "REUSED", "checkpoint_sha256": checkpoint_sha256, "fit_or_predict_call": False})


def validate_method_inputs(X: pd.DataFrame, metadata: pd.DataFrame, y: pd.Series | None = None) -> None:
    """Validate exact calendar feature schema and separate temporal identity."""
    validate_cv_raw_features(X)
    validate_random_forest_inputs(X, y)
    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("metadata must be a pandas DataFrame")
    required = {"row_identifier", "timestamp", "forecast_origin", "forecast_hour_index"}
    if set(metadata.columns) != required:
        raise ValueError(f"metadata columns must be exactly {sorted(required)}")
    if not metadata.index.equals(X.index) or len(metadata) != len(X):
        raise ValueError("metadata and features must align by DataFrame index")
    ids = metadata["row_identifier"]
    if ids.isna().any() or ids.duplicated().any() or not pd.api.types.is_integer_dtype(ids.dtype):
        raise ValueError("row_identifier must be nonmissing, unique integer identity")
    timestamps = metadata["timestamp"]
    if not all(isinstance(v, (pd.Timestamp,)) for v in timestamps.tolist()):
        raise TypeError("timestamp must contain datetime values, not row positions")
    if timestamps.duplicated().any() or not timestamps.is_monotonic_increasing:
        raise ValueError("timestamps must be unique and chronological")
    if not pd.api.types.is_integer_dtype(metadata["forecast_hour_index"].dtype):
        raise TypeError("forecast_hour_index must be integer metadata")
    seen: set[Any] = set()
    for row in metadata.itertuples(index=False):
        iso = validate_timestamp_identity(row.timestamp, int(row.row_identifier), row.forecast_origin, int(row.forecast_hour_index), seen)
        seen.add(int(row.row_identifier))
        if not iso:
            raise RuntimeError("unreachable timestamp validation result")
    if y is not None:
        if not isinstance(y, pd.Series) or not y.index.equals(X.index) or len(y) != len(X):
            raise ValueError("Development target must be an aligned pandas Series")
        values = y.to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Development target must be finite and nonnegative")


def fit_final_method(method_id: str, X_development: pd.DataFrame, y_development: pd.Series, metadata: pd.DataFrame, *, auth: dict[str, Any], ledger: SyntheticExecutionLedger, context: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
    """Fit exactly one synthetic method; no loader, test input or retry path."""
    verified = context or verify_preconditions()
    validate_synthetic_authorization(auth, "fit", method_id, verified)
    validate_method_inputs(X_development, metadata, y_development)
    estimator = build_final_method(method_id, verified)
    if method_id == "random_forest_reference":
        estimator = clone_unfitted_pipeline(estimator)
    before_X = X_development.copy(deep=True)
    before_y = y_development.copy(deep=True)
    attempt = ledger.begin("fit", method_id)
    started = time.perf_counter()
    try:
        estimator.fit(X_development, y_development)
        check_is_fitted(estimator)
        if not X_development.equals(before_X) or not y_development.equals(before_y):
            raise RuntimeError("fit mutated synthetic input")
    except Exception as exc:
        ledger.finish(attempt, success=False, detail=type(exc).__name__)
        raise
    duration = time.perf_counter() - started
    ledger.finish(attempt, success=True)
    return estimator, {"method_id": method_id, "attempt_id": f"synthetic-fit-{attempt:03d}", "fit_scope": "synthetic_development_only", "n_samples": int(len(X_development)), "fit_duration_seconds": float(duration), "status": "COMPLETE", "configuration_fingerprint": verified["method_registry"][method_id]["configuration_fingerprint"], "physical_fit_call": 1}


def predict_final_method(method_id: str, fitted_estimator: Any, X_test_features: pd.DataFrame, metadata: pd.DataFrame, *, auth: dict[str, Any], ledger: SyntheticExecutionLedger, context: dict[str, Any] | None = None, diagnostic: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Predict synthetic features only and return identity-aligned raw/clipped rows."""
    verified = context or verify_preconditions()
    validate_synthetic_authorization(auth, "diagnostic_predict" if diagnostic else "predict", method_id, verified)
    validate_method_inputs(X_test_features, metadata)
    check_is_fitted(fitted_estimator)
    before = X_test_features.copy(deep=True)
    call_kind = "diagnostic_predict" if diagnostic else "predict"
    attempt = ledger.begin(call_kind, method_id, diagnostic=diagnostic)
    started = time.perf_counter()
    try:
        raw = np.asarray(fitted_estimator.predict(X_test_features), dtype=np.float64)
        if raw.ndim != 1 or len(raw) != len(X_test_features) or not np.isfinite(raw).all():
            raise ValueError("predict must return a finite one-dimensional vector matching X")
        clipped = np.maximum(raw, 0.0)
        if not X_test_features.equals(before):
            raise RuntimeError("predict mutated synthetic feature input")
        rows = []
        seen: set[Any] = set()
        for idx in range(len(metadata)):
            m = metadata.iloc[idx]
            stamp = validate_timestamp_identity(m["timestamp"], int(m["row_identifier"]), m["forecast_origin"], int(m["forecast_hour_index"]), seen)
            seen.add(int(m["row_identifier"]))
            rows.append({"method_id": method_id, "row_identifier": int(m["row_identifier"]), "timestamp": stamp, "forecast_origin": m["forecast_origin"].isoformat(timespec="minutes"), "forecast_hour_index": int(m["forecast_hour_index"]), "raw_prediction": float(raw[idx]), "clipped_prediction": float(clipped[idx]), "clipping_applied": bool(raw[idx] != clipped[idx])})
    except Exception as exc:
        ledger.finish(attempt, success=False, detail=type(exc).__name__)
        raise
    duration = time.perf_counter() - started
    ledger.finish(attempt, success=True)
    diagnostics = {"method_id": method_id, "n_samples": int(len(raw)), "negative_prediction_count": int(np.count_nonzero(raw < 0.0)), "changed_prediction_count": int(np.count_nonzero(raw != clipped)), "raw_min": float(raw.min()), "raw_max": float(raw.max()), "raw_mean": float(raw.mean()), "clipped_min": float(clipped.min()), "clipped_max": float(clipped.max()), "clipped_mean": float(clipped.mean()), "predict_duration_seconds": float(duration), "diagnostic_call": diagnostic}
    return pd.DataFrame(rows), diagnostics


def assert_no_test_target_columns(X: pd.DataFrame) -> None:
    if set(X.columns) & FORBIDDEN_INPUTS:
        raise ValueError(f"Prediction feature frame contains forbidden target/metadata columns: {sorted(set(X.columns) & FORBIDDEN_INPUTS)}")

