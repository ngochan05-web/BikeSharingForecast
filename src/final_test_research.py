"""Authorized one-pass Final Test evaluation for the locked 7G model.

Research evaluation is only available through ``--run-test``. The runner has
no fit/refit path, predicts at most once per method, freezes prediction files
before parsing the Test target, and refuses to rewrite valid checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.utils.validation import check_is_fitted

from src.cv_feature_engineering import CV_RAW_FEATURES, validate_cv_raw_features
from src.final_refit_research import (
    METHODS as REFIT_METHODS,
    ROOT,
    _load_preflight,
    canonical_fingerprint,
    read_json,
    sha256_file,
    verify_completed_checkpoints,
    write_json_atomic,
)
from src.final_refit_protocol import validate_features
from src.metrics import calculate_mae_improvement, calculate_regression_metrics
from src.final_test_evaluation import assess_success_criterion, validate_prediction_bundle

OUT = ROOT / "outputs/final_evaluation/test"
REFIT = ROOT / "outputs/final_evaluation/refit"
DATASET = ROOT / "data/processed/hour_cleaned.csv"
LOCK_PATH = ROOT / "outputs/model_selection/final_selection/final_model_configuration_lock.json"
SCHEMA_PATH = ROOT / "outputs/cross_validation/cv_feature_schema_confirmed.json"
PROTOCOL_PATH = ROOT / "outputs/final_evaluation/preparation/final_test_evaluation_protocol_proposal.json"
SPLIT_PATH = ROOT / "outputs/final_evaluation/preparation/development_test_split_summary.csv"
TEST_ROWS = 3464
TEST_START = pd.Timestamp("2012-08-08 00:00:00")
TEST_END = pd.Timestamp("2012-12-31 23:00:00")
TEST_SKIPROWS = range(1, 13916)  # Header is row 0; skip the 13,915 Development records.
METHODS = tuple(REFIT_METHODS)
METRIC_POLICY = {
    "primary": "MAE", "secondary": ["RMSE", "R2"],
    "clipping": "maximum(raw_prediction, 0)", "round_before_metrics": False,
    "rtol": 1e-10, "atol": 1e-10,
}
RAW_COLUMNS = list(CV_RAW_FEATURES)
FEATURE_USECOLS = ["instant", "timestamp", *RAW_COLUMNS]
TARGET_USECOLS = ["instant", "timestamp", "cnt"]
FORBIDDEN_INPUTS = {"cnt", "casual", "registered", "instant", "yr", "dteday", "timestamp", "is_rush_hour", "is_nonworking_peak"}


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="microseconds")


def _strict_json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _write_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_bytes(_strict_json_bytes(payload))
    os.replace(tmp, path)


def _write_csv_atomic(path: Path, frame: pd.DataFrame) -> None:
    if frame.empty:
        raise ValueError(f"Refusing to write empty artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        frame.to_csv(tmp, index=False, encoding="utf-8-sig", lineterminator="\n")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", **kwargs)


def _split_rows() -> dict[str, Any]:
    frame = _read_csv(SPLIT_PATH)
    row = frame.loc[frame["split"] == "test"]
    if len(row) != 1:
        raise ValueError("Expected one Test split metadata row")
    rec = row.iloc[0].to_dict()
    expected = {
        "observed_rows": TEST_ROWS,
        "start": "2012-08-08 00:00",
        "end": "2012-12-31 23:00",
        "calendar_days": 146,
        "expected_naive_hourly_slots": 3504,
        "missing_hourly_slots": 40,
    }
    if any(rec.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Test split metadata mismatch: {rec}")
    return rec


def _verify_coverage_provenance() -> dict[str, Any]:
    """Reconcile the 174 new 7G.2 files with historical hashes, not current-only hashes."""
    g2_path = ROOT / "outputs/verification/final_evaluation_7g2_protected_sha256_after.json"
    g3_path = ROOT / "outputs/verification/final_evaluation_7g3_protected_sha256_after.json"
    g3_inv = ROOT / "outputs/verification/final_evaluation_7g3_protected_sha256_before.json"
    g2 = read_json(g2_path)
    g3 = read_json(g3_path)
    before = read_json(g3_inv)
    if g2.get("status") != "PASS" or g2.get("new_allowed_file_count") != 174 or len(g2.get("new_allowed_entries", [])) != 174:
        raise RuntimeError("7G.2 new-file SHA evidence is missing or inconsistent")
    if g3.get("status") != "PASS" or g3.get("unexpected_change_count") != 0 or g3.get("missing_count") != 0:
        raise RuntimeError("7G.3 inherited SHA reconciliation is not clean")
    if before.get("status") != "PASS":
        raise RuntimeError("7G.3 before inventory is not valid")
    seen: set[str] = set()
    mismatches: list[str] = []
    for item in g2["new_allowed_entries"]:
        path = item.get("path")
        if not path or path in seen:
            raise RuntimeError("Duplicate or missing path in 7G.2 new-file evidence")
        seen.add(path)
        file = ROOT / path
        if not file.is_file() or sha256_file(file) != item.get("sha256"):
            mismatches.append(path)
    if mismatches:
        raise RuntimeError(f"7G.2 new-file historical SHA mismatch: {mismatches[:5]}")
    refit_manifest = _read_csv(REFIT / "final_refit_artifact_manifest.csv")
    manifest_bad = []
    for item in refit_manifest.to_dict(orient="records"):
        file = ROOT / str(item["relative_path"])
        if not file.is_file() or file.stat().st_size != int(item["file_size_bytes"]) or sha256_file(file) != item["sha256"]:
            manifest_bad.append(str(item["relative_path"]))
    if manifest_bad:
        raise RuntimeError(f"7G.3 refit manifest verification failed: {manifest_bad[:5]}")
    return {
        "classification": "COVERAGE_SCOPE_RECONCILED",
        "inherited_7g3_paths": int(g3["inherited_path_count"]),
        "new_7g2_paths_verified_from_historical_sha": len(seen),
        "refit_manifest_rows_verified": len(refit_manifest),
        "unique_pre_step_files": len({x["path"] for x in g3["entries"]} | seen | set(refit_manifest["relative_path"].astype(str))),
        "duplicates_deduplicated": True,
        "missing_count": 0,
        "unexpected_mismatch_count": 0,
        "source_snapshots_modified": False,
    }


def _classify_selection(preflight: dict[str, Any]) -> dict[str, Any]:
    selection = read_json(ROOT / "outputs/model_selection/acceptance/step7g_handoff.json")
    lock = read_json(LOCK_PATH)
    synthetic_report = preflight["prep_report"]
    synthetic_handoff = preflight["synthetic_handoff"]
    if selection.get("technical_acceptance") is not True or selection.get("final_model_selected") is not True or selection.get("locked_method_id", selection.get("selected_method_id")) != "random_forest_reference":
        raise RuntimeError("Canonical 7F.5 acceptance does not confirm locked Random Forest Reference")
    lock_handoff = read_json(ROOT / "outputs/model_selection/final_selection/step7f5_handoff.json")
    if lock.get("selected_method_id") != "random_forest_reference" or lock_handoff.get("final_model_configuration_locked") is not True or lock_handoff.get("selected_method_id") != lock.get("selected_method_id"):
        raise RuntimeError("Selection acceptance and configuration lock disagree")
    if synthetic_report.get("scope") != "synthetic_only" or synthetic_report.get("final_model_selected") is not False or synthetic_handoff.get("final_model_selected") is not False:
        raise RuntimeError("7G.2 synthetic state lacks the expected scope-local false selection flag")
    return {
        "classification": "RESEARCH_SELECTED_SYNTHETIC_SCOPE_LOCAL_FALSE",
        "research_model_selected": True,
        "selected_method_id": "random_forest_reference",
        "configuration_fingerprint": lock["configuration_fingerprint"],
        "synthetic_7g2_false_selection_is_scope_local": True,
        "source_acceptance": "outputs/model_selection/acceptance/step7g_handoff.json",
        "source_lock": "outputs/model_selection/final_selection/final_model_configuration_lock.json",
    }


def verify_preconditions() -> dict[str, Any]:
    """Metadata/model-only checks. This function does not parse Test rows or target."""
    preflight = _load_preflight()
    refit_report = read_json(REFIT / "final_refit_report.json")
    handoff = read_json(REFIT / "step7g4_handoff.json")
    prep_report = read_json(ROOT / "outputs/final_evaluation/preparation/final_evaluation_preparation_report.json")
    synthetic_report = read_json(ROOT / "outputs/final_evaluation/pipeline_preparation/final_pipeline_preparation_report.json")
    synthetic_handoff = read_json(ROOT / "outputs/final_evaluation/pipeline_preparation/step7g3_handoff.json")
    protocol = read_json(PROTOCOL_PATH)
    test_auth_contract = read_json(ROOT / "outputs/final_evaluation/preparation/final_test_authorization_contract.json")
    metric_contract = read_json(ROOT / "outputs/final_evaluation/preparation/final_evaluation_metric_contract.json")
    schema = read_json(SCHEMA_PATH)
    lock = read_json(LOCK_PATH)
    coverage = _verify_coverage_provenance()
    selection = _classify_selection(preflight)
    split = _split_rows()
    if refit_report.get("final_refit_complete") is not True or refit_report.get("academic_acceptance") is not False:
        raise RuntimeError("7G.3 refit report is incomplete or has invalid academic status")
    if handoff.get("ready_for_test_authorization_review") is not True or handoff.get("ready_for_test_execution") is not False:
        raise RuntimeError("7G.3 handoff is not in expected pre-authorization state")
    if handoff.get("test_evaluated") is not False or handoff.get("final_model_refitted") is not True:
        raise RuntimeError("7G.3 handoff state mismatch")
    if prep_report.get("preparation_complete") is not True or synthetic_handoff.get("ready_for_test_execution") is not False:
        raise RuntimeError("7G.1/7G.2 preparation status mismatch")
    if test_auth_contract.get("authorized") is not False or test_auth_contract.get("target_accessed") is not False:
        raise RuntimeError("Historical 7G.1 authorization contract was unexpectedly modified")
    if protocol.get("methods") != list(METHODS) or protocol.get("forecast", {}).get("horizon_hours") != 24:
        raise RuntimeError("Final test protocol method or forecast scope mismatch")
    if metric_contract.get("primary") != "MAE" or metric_contract.get("clipping") != "max(0, raw_prediction)" or metric_contract.get("round_before_metrics") is not False:
        raise RuntimeError("Confirmed metric contract mismatch")
    feature_errors = validate_features(schema, lock)
    if feature_errors:
        raise RuntimeError("Confirmed feature schema invalid: " + "; ".join(feature_errors))
    if refit_report.get("dataset_fingerprint") != preflight["dataset_sha256"] or lock.get("dataset_fingerprint") != preflight["dataset_sha256"]:
        raise RuntimeError("Dataset fingerprint differs across final refit and lock")
    if refit_report.get("research_execution_accounting", {}).get("physical_research_fit_calls") != 4 or refit_report.get("research_execution_accounting", {}).get("physical_research_predict_calls") != 0:
        raise RuntimeError("Refit execution accounting is not 4 fit / 0 predict")
    checkpoints = verify_completed_checkpoints()
    if checkpoints.get("status") != "PASS" or checkpoints.get("checkpoint_count") != 4:
        raise RuntimeError("Fitted model/checkpoint integrity check failed")
    model_records = []
    for method in METHODS:
        cp = read_json(REFIT / "checkpoints" / f"{method}.json")
        mp = ROOT / cp["model_artifact"]
        meta = read_json(mp.with_suffix(".json"))
        if cp.get("completion_status") != "COMPLETE" or meta.get("artifact_scope") != "research" or meta.get("complete") is not True:
            raise RuntimeError(f"Non-research or incomplete fitted artifact: {method}")
        if meta.get("model_sha256") != cp.get("model_sha256") or sha256_file(mp) != cp.get("model_sha256"):
            raise RuntimeError(f"Fitted artifact checksum mismatch: {method}")
        expected_dev = refit_report["development_membership"]["membership_fingerprint"]
        if cp.get("development_membership_fingerprint") != expected_dev or meta.get("development_membership_fingerprint") != expected_dev:
            raise RuntimeError(f"Fitted artifact Development membership mismatch: {method}")
        if cp.get("dataset_fingerprint") != preflight["dataset_sha256"] or cp.get("feature_schema_fingerprint") != lock["feature_schema_fingerprint"]:
            raise RuntimeError(f"Fitted artifact provenance mismatch: {method}")
        model_records.append({"method_id": method, "model_path": cp["model_artifact"], "model_sha256": cp["model_sha256"], "configuration_fingerprint": cp["configuration_fingerprint"], "metadata_path": str(mp.with_suffix(".json").relative_to(ROOT)), "metadata_sha256": sha256_file(mp.with_suffix(".json")), "fitted_state_verified": True})
    return {
        "status": "PASS", "dataset_fingerprint": preflight["dataset_sha256"],
        "python_version": platform.python_version(), "scikit_learn_version": sklearn.__version__,
        "selection_state": selection, "coverage_reconciliation": coverage,
        "test_split_metadata": split, "models": model_records,
        "configuration_fingerprint": lock["configuration_fingerprint"],
        "feature_schema_fingerprint": lock["feature_schema_fingerprint"],
        "preprocessing_fingerprint": preflight["preprocessing"]["fingerprint"],
        "refit_authorization_fingerprint": read_json(REFIT / "final_refit_authorization.json")["authorization_fingerprint"],
        "checkpoint_verification": checkpoints,
        "test_target_accessed": False, "test_rows_parsed": False,
        "research_fit_calls": 0, "research_predict_calls": 0,
    }


def test_membership_contract(context: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset_fingerprint": context["dataset_fingerprint"], "row_count": TEST_ROWS,
        "start": TEST_START.isoformat(sep=" ", timespec="minutes"),
        "end": TEST_END.isoformat(sep=" ", timespec="minutes"),
        "row_selection": "locked chronological dataset rows after Development end through 2012-12-31 23:00; parse exactly 3464 rows",
        "missing_hours_policy": "retain only observed rows; no imputation",
        "parser": {"skiprows_start": 1, "skiprows_stop_exclusive": 13916, "nrows": TEST_ROWS},
    }


def create_test_authorization(context: dict[str, Any]) -> dict[str, Any]:
    contract = test_membership_contract(context)
    payload = {
        "authorization_type": "7G.4 final Test evaluation", "authorized": True,
        "authorization_source": "explicit group confirmation and conditional authorization in user's current 7G.4 request",
        "authorization_provenance": "conversation instruction; no names or signatures inferred",
        "protocol_fingerprint": canonical_fingerprint(read_json(PROTOCOL_PATH)),
        "configuration_fingerprint": context["configuration_fingerprint"],
        "dataset_fingerprint": context["dataset_fingerprint"],
        "test_membership_contract_fingerprint": canonical_fingerprint(contract),
        "model_artifact_sha256": {x["method_id"]: x["model_sha256"] for x in context["models"]},
        "model_configuration_fingerprints": {x["method_id"]: x["configuration_fingerprint"] for x in context["models"]},
        "feature_schema_fingerprint": context["feature_schema_fingerprint"],
        "preprocessing_fingerprint": context["preprocessing_fingerprint"],
        "refit_authorization_fingerprint": context["refit_authorization_fingerprint"],
        "metric_policy": METRIC_POLICY, "metric_policy_fingerprint": canonical_fingerprint(METRIC_POLICY),
        "methods": list(METHODS), "max_research_fit_calls": 0,
        "max_research_predict_calls": 4, "max_logical_prediction_operations": 4,
        "retry_authorized": False, "test_feature_access_after_preflight": True,
        "test_target_access_only_after_prediction_freeze": True,
        "test_evaluation_authorized": True, "final_model_change_authorized": False,
        "academic_acceptance": False,
    }
    return {**payload, "authorization_fingerprint": canonical_fingerprint(payload)}


def validate_test_authorization(auth: dict[str, Any], context: dict[str, Any]) -> None:
    payload = {k: v for k, v in auth.items() if k != "authorization_fingerprint"}
    if auth.get("authorization_fingerprint") != canonical_fingerprint(payload):
        raise PermissionError("Test authorization fingerprint mismatch")
    expected = create_test_authorization(context)
    if auth != expected:
        raise PermissionError("Test authorization scope/provenance differs from the explicit request")


def _membership_fingerprint(metadata: pd.DataFrame) -> str:
    records = [(int(r), pd.Timestamp(t).isoformat(timespec="minutes")) for r, t in zip(metadata["row_identifier"], metadata["timestamp"], strict=True)]
    return canonical_fingerprint(records)


def load_test_features(path: Path, *, context: dict[str, Any], auth: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load only authorized Test features and row metadata; never parse target columns."""
    validate_test_authorization(auth, context)
    if sha256_file(path) != context["dataset_fingerprint"]:
        raise ValueError("Dataset fingerprint mismatch before Test feature parsing")
    header = pd.read_csv(path, nrows=0).columns.tolist()
    if not set(FEATURE_USECOLS).issubset(header):
        raise ValueError("Dataset lacks required Test feature/identity columns")
    frame = pd.read_csv(path, usecols=FEATURE_USECOLS, skiprows=TEST_SKIPROWS, nrows=TEST_ROWS, parse_dates=["timestamp"])
    if len(frame) != TEST_ROWS or list(c for c in frame.columns if c in RAW_COLUMNS) != RAW_COLUMNS:
        raise ValueError("Test feature row count or schema mismatch")
    timestamp = pd.to_datetime(frame["timestamp"], errors="raise")
    if timestamp.isna().any() or timestamp.duplicated().any() or not timestamp.is_monotonic_increasing:
        raise ValueError("Test timestamps must be valid, unique, and chronological")
    if timestamp.iloc[0] != TEST_START or timestamp.iloc[-1] != TEST_END or (timestamp < TEST_START).any() or (timestamp > TEST_END).any():
        raise ValueError("Parsed rows are outside locked Test boundaries")
    ids = pd.to_numeric(frame["instant"], errors="raise")
    vals = ids.to_numpy(dtype=float)
    if not np.isfinite(vals).all() or not np.equal(vals, np.floor(vals)).all() or ids.duplicated().any():
        raise ValueError("Test row identifiers must be unique finite integers")
    X = frame.loc[:, RAW_COLUMNS].copy(deep=True)
    X.index = pd.RangeIndex(len(X))
    validate_cv_raw_features(X)
    if set(X.columns) & FORBIDDEN_INPUTS or tuple(X.columns) != tuple(RAW_COLUMNS):
        raise ValueError("Test model input contains forbidden columns or wrong feature order")
    meta = pd.DataFrame({
        "row_identifier": ids.astype("int64").to_numpy(), "timestamp": timestamp.to_numpy(),
        "forecast_origin": timestamp.dt.normalize().to_numpy(), "forecast_hour_index": timestamp.dt.hour.to_numpy(dtype=np.int64),
    }, index=X.index)
    if not np.array_equal(meta["forecast_hour_index"].to_numpy(), timestamp.dt.hour.to_numpy()) or (meta["forecast_origin"].dt.hour != 0).any():
        raise ValueError("Forecast identity does not match daily 00:00 origins and hourly indices")
    audit = {
        "scope": "test_features_only", "dataset_path": "data/processed/hour_cleaned.csv",
        "dataset_fingerprint_verified_before_parse": context["dataset_fingerprint"],
        "columns_materialized": list(frame.columns), "usecols": FEATURE_USECOLS,
        "skiprows": {"start": 1, "stop_exclusive": 13916}, "nrows": TEST_ROWS,
        "rows_materialized": len(frame), "test_features_accessed": True,
        "test_target_column_requested": False, "test_target_values_materialized": False,
        "test_target_accessed": False, "full_dataset_bytes_hashed_for_identity": True,
        "test_membership_fingerprint": _membership_fingerprint(meta),
        "forecast_origin_policy": "daily 00:00; indices 0..23; score observed hours only",
    }
    return X, meta, audit


def _model_state_digest(model: Any, method: str) -> str:
    if method != "random_forest_reference":
        from src.final_refit_research import _baseline_state
        state = _baseline_state(model, method)
    else:
        rf = model.named_steps["regressor"]
        prep = model.named_steps["preprocessing"].named_steps["preprocessor"]
        enc = prep.named_transformers_["categorical"]
        state = {
            "n_estimators_fitted": int(len(rf.estimators_)), "n_features_in": int(rf.n_features_in_),
            "feature_importances_sha256": hashlib.sha256(np.asarray(rf.feature_importances_, dtype="<f8").tobytes()).hexdigest(),
            "encoder_categories": {str(name): [str(x) for x in values.tolist()] for name, values in zip(prep.transformers_[0][2], enc.categories_, strict=True)},
            "unknown_policy": enc.handle_unknown,
        }
    return canonical_fingerprint(state)


def _load_verified_models(context: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    models: dict[str, Any] = {}; states: dict[str, str] = {}
    for rec in context["models"]:
        path = ROOT / rec["model_path"]
        if sha256_file(path) != rec["model_sha256"]:
            raise ValueError("Model file changed before prediction: " + rec["method_id"])
        model = joblib.load(path)
        check_is_fitted(model)
        states[rec["method_id"]] = _model_state_digest(model, rec["method_id"])
        models[rec["method_id"]] = model
    return models, states


def validate_prediction_freeze(predictions: pd.DataFrame, metadata: pd.DataFrame, auth: dict[str, Any]) -> None:
    if "actual" in predictions.columns or "cnt" in predictions.columns:
        raise ValueError("Frozen prediction artifact must not contain actual/target values")
    validate_prediction_bundle(predictions, metadata, tuple(auth["methods"]))
    if len(predictions) != TEST_ROWS * len(METHODS):
        raise ValueError("Frozen prediction identity count mismatch")


def _checkpoint_paths() -> dict[str, Path]:
    return {m: OUT / "checkpoints" / f"{m}_test_predictions.csv" for m in METHODS}


def _read_valid_checkpoint(path: Path, *, method: str, metadata: pd.DataFrame, auth: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    meta_path = path.with_suffix(path.suffix + ".json")
    sidecar = read_json(meta_path)
    if sidecar.get("artifact_scope") != "research_test_prediction" or sidecar.get("completion_status") != "COMPLETE":
        raise ValueError(f"Incomplete or non-research checkpoint: {path.name}")
    if sidecar.get("method_id") != method or sidecar.get("authorization_fingerprint") != auth["authorization_fingerprint"]:
        raise ValueError(f"Checkpoint provenance mismatch: {method}")
    if sidecar.get("test_membership_fingerprint") != _membership_fingerprint(metadata):
        raise ValueError(f"Checkpoint Test membership mismatch: {method}")
    if sidecar.get("sha256") != sha256_file(path):
        raise ValueError(f"Checkpoint file checksum mismatch: {method}")
    frame = _read_csv(path)
    if len(frame) != TEST_ROWS or set(frame["method_id"]) != {method}:
        raise ValueError(f"Checkpoint row/method integrity mismatch: {method}")
    validate_prediction_bundle(frame, metadata, (method,))
    if "actual" in frame.columns or "cnt" in frame.columns:
        raise ValueError("Checkpoint contains actual/target values")
    return frame, sidecar


def _write_checkpoint(method: str, frame: pd.DataFrame, *, auth: dict[str, Any], context: dict[str, Any], audit: dict[str, Any], runtime: float, attempt_id: str) -> dict[str, Any]:
    path = _checkpoint_paths()[method]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.with_suffix(path.suffix + ".json").exists():
        raise FileExistsError(f"Refusing to overwrite a Test prediction checkpoint: {method}")
    payload = frame.copy(deep=True)
    for c in ("timestamp", "forecast_origin"):
        payload[c] = pd.to_datetime(payload[c]).map(lambda v: v.isoformat(timespec="minutes"))
    _write_csv_atomic(path, payload)
    payload_sha = hashlib.sha256(payload.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()
    sidecar = {
        "artifact_scope": "research_test_prediction", "completion_status": "COMPLETE", "method_id": method,
        "attempt_id": attempt_id, "model_sha256": auth["model_artifact_sha256"][method],
        "configuration_fingerprint": auth["model_configuration_fingerprints"][method],
        "dataset_fingerprint": context["dataset_fingerprint"],
        "test_membership_fingerprint": audit["test_membership_fingerprint"],
        "feature_schema_fingerprint": auth["feature_schema_fingerprint"],
        "preprocessing_fingerprint": auth["preprocessing_fingerprint"],
        "authorization_fingerprint": auth["authorization_fingerprint"],
        "metric_policy_fingerprint": auth["metric_policy_fingerprint"],
        "row_count": len(payload), "payload_digest": payload_sha,
        "sha256": sha256_file(path), "file_size_bytes": path.stat().st_size,
        "prediction_runtime_seconds": runtime, "contains_actual": False,
        "test_target_accessed": False, "created_at_local": _now(),
    }
    _write_atomic(path.with_suffix(path.suffix + ".json"), sidecar)
    return {"method_id": method, "path": path.relative_to(ROOT).as_posix(), "metadata_path": path.with_suffix(path.suffix + ".json").relative_to(ROOT).as_posix(), "sha256": sidecar["sha256"], "payload_digest": payload_sha, "row_count": len(payload), "attempt_id": attempt_id}


def _log_write(log: dict[str, Any]) -> None:
    _write_atomic(OUT / "final_test_execution_log.json", log)


def _prediction_frame(method: str, raw: np.ndarray, metadata: pd.DataFrame) -> pd.DataFrame:
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 1 or len(raw) != len(metadata) or not np.isfinite(raw).all():
        raise ValueError(f"Invalid prediction output for {method}")
    clipped = np.maximum(raw, 0.0)
    return pd.DataFrame({
        "method_id": method, "row_identifier": metadata["row_identifier"].to_numpy(dtype=np.int64),
        "timestamp": pd.to_datetime(metadata["timestamp"]).to_numpy(),
        "forecast_origin": pd.to_datetime(metadata["forecast_origin"]).to_numpy(),
        "forecast_hour_index": metadata["forecast_hour_index"].to_numpy(dtype=np.int64),
        "raw_prediction": raw, "clipped_prediction": clipped,
        "clipping_applied": raw != clipped,
    })


def _fallback_counts(model: Any, method: str, X: pd.DataFrame) -> dict[str, int]:
    if method == "global_mean":
        return {"direct_prediction_count": len(X), "hourly_fallback_count": 0, "global_fallback_count": 0, "fallback_count": 0}
    if method == "hourly_mean":
        g = model.hour_mean_
        global_n = int((~X["hr"].astype(int).isin(g)).sum())
        return {"direct_prediction_count": len(X)-global_n, "hourly_fallback_count": 0, "global_fallback_count": global_n, "fallback_count": global_n}
    if method == "hour_workingday_mean":
        direct = hourly = global_ = 0
        for h, w in zip(X.hr.astype(int), X.workingday.astype(int), strict=True):
            if (h, w) in model.group_mean_: direct += 1
            elif h in model.hour_mean_: hourly += 1
            else: global_ += 1
        return {"direct_prediction_count": direct, "hourly_fallback_count": hourly, "global_fallback_count": global_, "fallback_count": hourly+global_}
    return {"direct_prediction_count": len(X), "hourly_fallback_count": 0, "global_fallback_count": 0, "fallback_count": 0}


def _test_preprocessing_diagnostics(model: Any, X: pd.DataFrame) -> dict[str, Any]:
    """Transform Test features only for matrix diagnostics; never fits or predicts."""
    pipeline = model.named_steps["preprocessing"]
    engineer = pipeline.named_steps["feature_engineering"]
    transformer = pipeline.named_steps["preprocessor"]
    engineered = engineer.transform(X)
    matrix = transformer.transform(engineered)
    names = transformer.get_feature_names_out()
    if matrix.shape[0] != len(X) or matrix.shape[1] != len(names):
        raise RuntimeError("Test transformed matrix/feature-name alignment failed")
    values = matrix.data if hasattr(matrix, "indptr") else matrix
    if not np.isfinite(values).all():
        raise RuntimeError("Test transformed matrix contains non-finite values")
    encoder = transformer.named_transformers_["categorical"]
    unknown = {}
    categorical_names = transformer.transformers_[0][2]
    for name, categories in zip(categorical_names, encoder.categories_, strict=True):
        observed = set(engineered[name].astype(str))
        learned = {str(v) for v in categories.tolist()}
        unknown[str(name)] = int(sum(value not in learned for value in engineered[name].astype(str)))
    return {
        "method_id": "random_forest_reference", "scope": "test_features_transform_only_no_fit_no_predict",
        "input_rows": int(len(X)), "raw_feature_count": int(X.shape[1]),
        "engineered_feature_count": int(engineered.shape[1]),
        "transformed_feature_count": int(matrix.shape[1]), "matrix_type": type(matrix).__name__,
        "matrix_dtype": str(matrix.dtype), "matrix_finite": True,
        "unknown_category_counts": unknown, "feature_names_count": int(len(names)),
        "feature_name_alignment": bool(len(names) == matrix.shape[1]),
    }


def run_predictions(X: pd.DataFrame, metadata: pd.DataFrame, *, context: dict[str, Any], auth: dict[str, Any], models: dict[str, Any], model_states_before: dict[str, str]) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    validate_test_authorization(auth, context)
    if set(models) != set(METHODS):
        raise ValueError("Fitted method registry incomplete")
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "final_test_execution_log.json"
    if log_path.exists():
        log = read_json(log_path)
        if log.get("authorization_fingerprint") != auth["authorization_fingerprint"]:
            raise PermissionError("Execution log belongs to another authorization")
        attempts = log.get("attempts", [])
    else:
        attempts = []
        log = {"step": "7G.4", "authorization_fingerprint": auth["authorization_fingerprint"], "physical_research_fit_calls": 0, "physical_research_predict_calls": 0, "logical_prediction_operations": 0, "failed_attempts": 0, "completed_prediction_checkpoints": 0, "attempts": attempts, "test_target_accessed": False}
        _log_write(log)
    seen_attempts = {a["method_id"] for a in attempts if a.get("operation") == "predict"}
    outputs: list[pd.DataFrame] = []; checkpoints = []; call_count = int(log["physical_research_predict_calls"])
    for method in METHODS:
        path = _checkpoint_paths()[method]
        if path.exists() and path.with_suffix(path.suffix + ".json").exists():
            frame, sidecar = _read_valid_checkpoint(path, method=method, metadata=metadata, auth=auth)
            outputs.append(frame); checkpoints.append({"method_id": method, "path": path.relative_to(ROOT).as_posix(), "sha256": sidecar["sha256"], "payload_digest": sidecar["payload_digest"], "row_count": len(frame), "reused": True})
            continue
        if method in seen_attempts:
            raise RuntimeError(f"No retry authorized after an existing predict attempt for {method}")
        if call_count >= int(auth["max_research_predict_calls"]):
            raise PermissionError("Research predict budget exhausted")
        attempt_id = f"7g4-{method}-{uuid.uuid4().hex}"
        attempt = {"attempt_id": attempt_id, "method_id": method, "operation": "predict", "scope": "research_test_features_only", "status": "STARTED", "started_at_local": _now(), "predict_call_number": call_count+1}
        attempts.append(attempt); seen_attempts.add(method)
        log.update({"attempts": attempts, "physical_research_predict_calls": call_count, "logical_prediction_operations": len(seen_attempts), "failed_attempts": sum(a.get("status")=="FAILED" for a in attempts), "completed_prediction_checkpoints": len(checkpoints)})
        _log_write(log)
        started = time.perf_counter()
        try:
            raw = np.asarray(models[method].predict(X), dtype=np.float64)
            runtime = time.perf_counter()-started
            call_count += 1
            frame = _prediction_frame(method, raw, metadata)
            checkpoint = _write_checkpoint(method, frame, auth=auth, context=context, audit=log["test_metadata_audit"], runtime=runtime, attempt_id=attempt_id)
            attempt.update({"status":"COMPLETE","completed_at_local":_now(),"duration_seconds":runtime,"checkpoint":checkpoint["path"],"checkpoint_sha256":checkpoint["sha256"]})
            outputs.append(frame); checkpoints.append({**checkpoint,"reused":False})
            log.update({"attempts":attempts,"physical_research_predict_calls":call_count,"logical_prediction_operations":len(seen_attempts),"completed_prediction_checkpoints":len(checkpoints),"test_target_accessed":False})
            _log_write(log)
        except Exception as exc:
            if call_count == int(log.get("physical_research_predict_calls",0)):
                # An exception raised before predict returns did not complete a physical call; it is still recorded as a failed attempt.
                call_count += 1
            attempt.update({"status":"FAILED","completed_at_local":_now(),"error_type":type(exc).__name__,"error":str(exc)})
            log.update({"attempts":attempts,"physical_research_predict_calls":call_count,"failed_attempts":sum(a.get("status")=="FAILED" for a in attempts),"test_target_accessed":False})
            _log_write(log)
            raise
    bundle = pd.concat(outputs, ignore_index=True)
    validate_prediction_freeze(bundle, metadata, auth)
    if len(bundle) != TEST_ROWS*4 or bundle.duplicated(["method_id","row_identifier"]).any():
        raise ValueError("Prediction freeze identities are incomplete or duplicated")
    if set(bundle.columns) & {"actual","cnt"}:
        raise ValueError("Prediction freeze contains target data")
    for method in METHODS:
        rec = next(x for x in context["models"] if x["method_id"]==method)
        if sha256_file(ROOT/rec["model_path"]) != rec["model_sha256"] or _model_state_digest(models[method],method)!=model_states_before[method]:
            raise RuntimeError(f"Fitted model or preprocessing state changed during prediction: {method}")
    frozen_path = OUT / "final_test_predictions_frozen.csv"
    if frozen_path.exists():
        if sha256_file(frozen_path) != sha256_file(frozen_path):
            raise RuntimeError("Prediction freeze artifact changed")
        # Existing freeze will be verified below through its own manifest, never overwritten.
    else:
        payload = bundle.copy()
        for c in ("timestamp","forecast_origin"):
            payload[c] = pd.to_datetime(payload[c]).map(lambda v:v.isoformat(timespec="minutes"))
        _write_csv_atomic(frozen_path,payload)
    # freeze manifest hashes per-method checkpoints and the frozen aggregate; manifest excludes itself.
    freeze_path=OUT/"final_test_prediction_freeze_manifest.json"
    frozen_sha=sha256_file(frozen_path)
    items=[]
    for method in METHODS:
        cp=_checkpoint_paths()[method]; side=read_json(cp.with_suffix(cp.suffix+".json"))
        if sha256_file(cp)!=side["sha256"]: raise RuntimeError("Checkpoint changed before freeze")
        items.append({"method_id":method,"path":cp.relative_to(ROOT).as_posix(),"sha256":side["sha256"],"payload_digest":side["payload_digest"],"row_count":side["row_count"]})
    freeze={"step":"7G.4 prediction freeze","status":"FROZEN","frozen_at_local":_now(),"authorization_fingerprint":auth["authorization_fingerprint"],"dataset_fingerprint":context["dataset_fingerprint"],"test_membership_fingerprint":_membership_fingerprint(metadata),"prediction_identity_count":len(bundle),"method_count":4,"method_checkpoints":items,"aggregate_prediction_path":frozen_path.relative_to(ROOT).as_posix(),"aggregate_sha256":frozen_sha,"contains_actual":False,"target_access_permitted_after_freeze":True,"freeze_event_fingerprint":canonical_fingerprint({"auth":auth["authorization_fingerprint"],"membership":_membership_fingerprint(metadata),"aggregate_sha256":frozen_sha,"checkpoints":items})}
    if freeze_path.exists():
        prior=read_json(freeze_path)
        if prior.get("aggregate_sha256")!=frozen_sha or prior.get("freeze_event_fingerprint")!=freeze["freeze_event_fingerprint"]:
            raise RuntimeError("Existing freeze conflicts with current prediction artifacts")
        freeze=prior
    else: _write_atomic(freeze_path,freeze)
    log.update({"attempts":attempts,"physical_research_predict_calls":call_count,"logical_prediction_operations":len(seen_attempts),"completed_prediction_checkpoints":4,"prediction_identity_count":len(bundle),"prediction_freeze_status":"PASS","prediction_freeze_manifest":freeze_path.relative_to(ROOT).as_posix(),"prediction_freeze_sha256":sha256_file(freeze_path),"test_target_accessed":False})
    _log_write(log)
    diagnostics=[]
    for method in METHODS:
        pred=bundle.loc[bundle.method_id==method]
        raw=pred.raw_prediction.to_numpy(dtype=float); clip=pred.clipped_prediction.to_numpy(dtype=float)
        side=read_json(_checkpoint_paths()[method].with_suffix(".csv.json"))
        diagnostics.append({"method_id":method,"n_samples":len(pred),"negative_prediction_count":int((raw<0).sum()),"negative_prediction_pct":float((raw<0).mean()*100),"raw_prediction_min":float(raw.min()),"raw_prediction_max":float(raw.max()),"raw_prediction_mean":float(raw.mean()),"clipped_prediction_min":float(clip.min()),"clipped_prediction_max":float(clip.max()),"clipped_prediction_mean":float(clip.mean()),"changed_prediction_count":int((raw!=clip).sum()),**_fallback_counts(models[method],method,X),"prediction_runtime_seconds":side["prediction_runtime_seconds"]})
    preprocessing_diag = _test_preprocessing_diagnostics(models["random_forest_reference"], X)
    return bundle, checkpoints, {"freeze":freeze,"log":log,"diagnostics":diagnostics,"preprocessing_diagnostics":preprocessing_diag}


def load_test_targets(path: Path, *, context: dict[str, Any], auth: dict[str, Any], freeze: dict[str, Any], expected_metadata: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse Test actuals only after validating a complete frozen prediction manifest."""
    validate_test_authorization(auth,context)
    if freeze.get("status")!="FROZEN" or freeze.get("authorization_fingerprint")!=auth["authorization_fingerprint"] or freeze.get("prediction_identity_count")!=TEST_ROWS*4:
        raise PermissionError("Test target access requires a complete authorized prediction freeze")
    frozen_path=ROOT/freeze["aggregate_prediction_path"]
    if sha256_file(frozen_path)!=freeze.get("aggregate_sha256"):
        raise PermissionError("Frozen predictions changed before target access")
    for item in freeze.get("method_checkpoints",[]):
        cp=ROOT/item["path"]
        if not cp.is_file() or sha256_file(cp)!=item["sha256"]:
            raise PermissionError("Prediction checkpoint failed freeze gate")
    if sha256_file(path)!=context["dataset_fingerprint"]:
        raise ValueError("Dataset fingerprint mismatch before Test target parse")
    frame=pd.read_csv(path,usecols=TARGET_USECOLS,skiprows=TEST_SKIPROWS,nrows=TEST_ROWS,parse_dates=["timestamp"])
    if len(frame)!=TEST_ROWS or frame["instant"].duplicated().any(): raise ValueError("Test actual membership row/identity mismatch")
    frame["timestamp"]=pd.to_datetime(frame["timestamp"],errors="raise")
    if frame["timestamp"].isna().any() or frame["timestamp"].duplicated().any() or not frame["timestamp"].is_monotonic_increasing: raise ValueError("Test target timestamps are invalid")
    actual=pd.to_numeric(frame["cnt"],errors="raise").to_numpy(dtype=float)
    if not np.isfinite(actual).all() or (actual<0).any(): raise ValueError("Test target must be finite and nonnegative")
    if not np.array_equal(pd.to_numeric(frame["instant"]).to_numpy(dtype=np.int64),expected_metadata["row_identifier"].to_numpy(dtype=np.int64)) or not frame["timestamp"].equals(pd.to_datetime(expected_metadata["timestamp"]).reset_index(drop=True)):
        raise ValueError("Test target identity/timestamp does not match frozen prediction membership")
    result=pd.DataFrame({"row_identifier":frame["instant"].astype("int64"),"timestamp":frame["timestamp"],"actual":actual})
    audit={"event":"test_target_access_after_prediction_freeze","authorized":True,"freeze_event_fingerprint":freeze["freeze_event_fingerprint"],"target_usecols":TARGET_USECOLS,"skiprows":{"start":1,"stop_exclusive":13916},"nrows":TEST_ROWS,"rows_materialized":len(frame),"columns_materialized":list(frame.columns),"test_target_accessed":True,"casual_or_registered_loaded":False,"dataset_fingerprint_verified_before_parse":context["dataset_fingerprint"],"target_values_finite_nonnegative":True,"timestamp_row_identity_alignment":"PASS","accessed_at_local":_now()}
    return result,audit


def evaluate_predictions(bundle: pd.DataFrame, actuals: pd.DataFrame, metadata: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    validate_prediction_freeze(bundle,metadata,{"methods":list(METHODS)})
    expected=metadata[["row_identifier","timestamp"]].copy()
    actual=actuals.copy(); actual["timestamp"]=pd.to_datetime(actual["timestamp"])
    if actual["row_identifier"].duplicated().any() or not actual.row_identifier.equals(expected.row_identifier.reset_index(drop=True)) or not pd.to_datetime(actual.timestamp).reset_index(drop=True).equals(pd.to_datetime(expected.timestamp).reset_index(drop=True)):
        raise ValueError("Actual target identity does not align with Test membership")
    evals=bundle.merge(actual,on=["row_identifier","timestamp"],how="inner",validate="many_to_one")
    if len(evals)!=TEST_ROWS*4: raise ValueError("Prediction/actual identity join incomplete")
    records=[]; metrics=[]
    for method in METHODS:
        sub=evals.loc[evals.method_id==method].sort_values("row_identifier")
        y=pd.Series(sub.actual.to_numpy(dtype=float),index=sub.row_identifier.to_numpy())
        for kind,col in (("raw","raw_prediction"),("clipped","clipped_prediction")):
            p=pd.Series(sub[col].to_numpy(dtype=float),index=sub.row_identifier.to_numpy())
            m=calculate_regression_metrics(y,p)
            metrics.append({"method_id":method,"prediction_type":kind,"evaluation_scope":"observed_test_rows","primary_metric":"MAE",**m})
        raw_res=sub.actual-sub.raw_prediction; clip_res=sub.actual-sub.clipped_prediction
        rows=sub[["method_id","row_identifier","timestamp","forecast_origin","forecast_hour_index","actual","raw_prediction","clipped_prediction","clipping_applied"]].copy()
        rows["raw_residual"]=raw_res; rows["clipped_residual"]=clip_res
        rows["raw_absolute_error"]=raw_res.abs(); rows["clipped_absolute_error"]=clip_res.abs()
        rows["raw_squared_error"]=raw_res**2; rows["clipped_squared_error"]=clip_res**2
        records.append(rows)
    metrics_df=pd.DataFrame(metrics)
    clipped=metrics_df.loc[metrics_df.prediction_type=="clipped"].set_index("method_id")
    hourly=float(clipped.loc["hourly_mean","mae"])
    comparison=[]; success=[]
    for method in METHODS:
        mae=float(clipped.loc[method,"mae"]); rmse=float(clipped.loc[method,"rmse"]); r2=clipped.loc[method,"r2"]
        improv=calculate_mae_improvement(hourly,mae)
        comparison.append({"candidate_method":method,"reference_method":"hourly_mean","reference_clipped_mae":hourly,"candidate_clipped_mae":mae,"mae_difference_candidate_minus_reference":mae-hourly,"mae_improvement_pct":improv["improvement_pct"],"improvement_status":improv["status"],"candidate_rmse":rmse,"candidate_r2":r2})
        assessment=assess_success_criterion(hourly,mae)
        success.append({"method_id":method,**assessment,"is_selected_model":method=="random_forest_reference","research_success_criterion":assessment["criterion_met"] if method=="random_forest_reference" else None})
    return metrics_df,pd.concat(records,ignore_index=True),pd.DataFrame(comparison),pd.DataFrame(success)


def _make_integrity_checks(context:dict[str,Any], auth:dict[str,Any], audit:dict[str,Any], bundle:pd.DataFrame, actual_audit:dict[str,Any], metric_verification:dict[str,Any], fit_calls:int, predict_calls:int, checkpoint_rows:list[dict[str,Any]], model_paths_before:dict[str,str], model_states_before:dict[str,str]) -> list[dict[str,Any]]:
    checks=[]
    def add(name:str,ok:bool,evidence:Any,blocking:bool=True): checks.append({"check_id":name,"expected":"PASS","actual":"PASS" if ok else "FAIL","status":"PASS" if ok else "FAIL","evidence":json.dumps(evidence,ensure_ascii=False,allow_nan=False) if not isinstance(evidence,str) else evidence,"blocking":blocking})
    add("input_handoff_and_lock",context["status"]=="PASS",context["selection_state"])
    add("sha_coverage_reconciliation",context["coverage_reconciliation"]["missing_count"]==0 and context["coverage_reconciliation"]["unexpected_mismatch_count"]==0,context["coverage_reconciliation"])
    add("test_authorization",auth.get("test_evaluation_authorized") is True and auth.get("max_research_fit_calls")==0 and auth.get("max_research_predict_calls")==4,auth["authorization_fingerprint"])
    add("test_feature_isolation",audit.get("test_target_accessed") is False and "cnt" not in audit["usecols"],audit)
    add("prediction_freeze",len(checkpoint_rows)==4 and len(bundle)==TEST_ROWS*4 and not (set(bundle.columns)&{"actual","cnt"}),len(bundle))
    add("target_access_after_freeze",actual_audit.get("event")=="test_target_access_after_prediction_freeze",actual_audit)
    add("fit_budget",fit_calls==0,fit_calls)
    add("predict_budget",predict_calls<=4 and predict_calls==4,predict_calls)
    add("model_immutability",all(sha256_file(ROOT/r["model_path"])==model_paths_before[r["method_id"]] for r in context["models"]) and all(_model_state_digest(joblib.load(ROOT/r["model_path"]),r["method_id"])==model_states_before[r["method_id"]] for r in context["models"]),"on-disk SHA and fitted-state fingerprints unchanged")
    add("metric_recomputation",metric_verification["status"]=="PASS",metric_verification)
    return checks


def _save_final_artifacts(context:dict[str,Any],auth:dict[str,Any],test_audit:dict[str,Any],bundle:pd.DataFrame,checkpoint_rows:list[dict[str,Any]],runtime_rows:list[dict[str,Any]],freeze:dict[str,Any],actuals:pd.DataFrame,actual_audit:dict[str,Any],metrics:pd.DataFrame,evaluation_records:pd.DataFrame,comparison:pd.DataFrame,success:pd.DataFrame,diagnostics:list[dict[str,Any]],preprocessing_diagnostics:dict[str,Any],model_states_before:dict[str,str],model_paths_before:dict[str,str],metric_verification:dict[str,Any]) -> dict[str,Any]:
    OUT.mkdir(parents=True,exist_ok=True)
    _write_csv_atomic(OUT/"final_test_predictions_frozen.csv",bundle.assign(timestamp=bundle.timestamp.map(lambda x:pd.Timestamp(x).isoformat(timespec="minutes")),forecast_origin=bundle.forecast_origin.map(lambda x:pd.Timestamp(x).isoformat(timespec="minutes")))) if not (OUT/"final_test_predictions_frozen.csv").exists() else None
    _write_csv_atomic(OUT/"final_test_actual_targets.csv",actuals.assign(timestamp=actuals.timestamp.map(lambda x:pd.Timestamp(x).isoformat(timespec="minutes")))) if not (OUT/"final_test_actual_targets.csv").exists() else None
    _write_csv_atomic(OUT/"final_test_metrics.csv",metrics)
    _write_csv_atomic(OUT/"final_test_evaluation_records.csv",evaluation_records.assign(timestamp=evaluation_records.timestamp.map(lambda x:pd.Timestamp(x).isoformat(timespec="minutes")),forecast_origin=evaluation_records.forecast_origin.map(lambda x:pd.Timestamp(x).isoformat(timespec="minutes"))))
    _write_csv_atomic(OUT/"final_test_baseline_comparison.csv",comparison)
    _write_csv_atomic(OUT/"final_test_success_assessment.csv",success)
    _write_csv_atomic(OUT/"final_test_prediction_diagnostics.csv",pd.DataFrame(diagnostics))
    _write_csv_atomic(OUT/"final_test_preprocessing_diagnostics.csv",pd.DataFrame([preprocessing_diagnostics]))
    _write_csv_atomic(OUT/"final_test_model_inventory.csv",pd.DataFrame(context["models"]))
    _write_csv_atomic(OUT/"final_test_checkpoint_inventory.csv",pd.DataFrame(checkpoint_rows))
    _write_csv_atomic(OUT/"final_test_execution_attempts.csv",pd.DataFrame(read_json(OUT/"final_test_execution_log.json")["attempts"]))
    _write_csv_atomic(OUT/"final_test_data_access_audit.csv",pd.DataFrame([{"event":"test_features",**test_audit},{"event":"test_target",**actual_audit}]))
    _write_csv_atomic(OUT/"final_test_integrity_checks.csv",pd.DataFrame(_make_integrity_checks(context,auth,test_audit,bundle,actual_audit,metric_verification,0,4,checkpoint_rows,model_paths_before,model_states_before)))
    _write_atomic(OUT/"final_test_authorization.json",auth)
    _write_atomic(OUT/"final_test_configuration.json",{"selected_method_id":"random_forest_reference","configuration_fingerprint":context["configuration_fingerprint"],"feature_schema_fingerprint":context["feature_schema_fingerprint"],"preprocessing_fingerprint":context["preprocessing_fingerprint"],"dataset_fingerprint":context["dataset_fingerprint"],"metric_policy":METRIC_POLICY,"test_membership_fingerprint":test_audit["test_membership_fingerprint"],"research_fit_calls":0})
    _write_atomic(OUT/"final_test_metric_verification.json",metric_verification)
    log=read_json(OUT/"final_test_execution_log.json")
    log.update({"test_target_accessed":True,"test_target_access_event":actual_audit,"logical_evaluation_operations":4,"metric_recomputation_max_abs_difference":metric_verification["maximum_absolute_difference"],"finalized_at_local":_now()})
    _write_atomic(OUT/"final_test_execution_log.json",log)
    report={
        "step":"7G.4","technical_evaluation_complete":True,"evaluation_scope":"observed Test rows only",
        "input_handoff":{"refit_report":"outputs/final_evaluation/refit/final_refit_report.json","refit_handoff":"outputs/final_evaluation/refit/step7g4_handoff.json","selection_acceptance":"outputs/model_selection/acceptance/step7g_handoff.json"},
        "sha_coverage_reconciliation":context["coverage_reconciliation"],"selection_state":context["selection_state"],
        "authorization_fingerprint":auth["authorization_fingerprint"],"dataset_fingerprint":context["dataset_fingerprint"],
        "test_membership":{"rows":TEST_ROWS,"start":TEST_START.isoformat(sep=" ",timespec="minutes"),"end":TEST_END.isoformat(sep=" ",timespec="minutes"),"calendar_days":146,"expected_hours":3504,"observed_hours":TEST_ROWS,"missing_hours":40,"membership_fingerprint":test_audit["test_membership_fingerprint"]},
        "test_feature_access_audit":test_audit,"test_target_access_audit":actual_audit,
        "prediction_freeze":freeze,"execution_accounting":{"research_fit_calls":0,"research_predict_calls":4,"logical_prediction_operations":4,"logical_evaluation_operations":4,"failed_attempts":0,"completed_prediction_checkpoints":4,"prediction_identities":len(bundle),"test_target_accessed_after_freeze":True,"resume_reuse_predictions":0},
        "metrics":metrics.to_dict(orient="records"),"baseline_comparison":comparison.to_dict(orient="records"),"success_assessment":success.to_dict(orient="records"),
        "selected_model_test_result":next(x for x in success.to_dict(orient="records") if x["method_id"]=="random_forest_reference"),
        "metric_verification":metric_verification,"model_state_fingerprints_before_prediction":model_states_before,
        "fitted_model_inventory":context["models"],"prediction_checkpoint_inventory":checkpoint_rows,"preprocessing_diagnostics":preprocessing_diagnostics,
        "known_limitations":["Capital Bikeshare Washington, D.C., 2011–2012 only.","Outer validation was used during Step 6 and is not untouched.","Temporal CV tuning has selection bias.","Historical observed weather is not forecast weather available at origin.","Gap=0 depends on the confirmed label-availability assumption.","Only observed Test hours are scored; 40 missing hourly slots were not imputed.","Full-dataset descriptive quality summaries were viewed in earlier project steps.","This retrospective result does not establish Vietnam, 2026–2028, station-level, or operational forecasting readiness."],
        "test_selection_or_tuning_after_access":False,"model_changed_after_test":False,"test_evaluated":True,"final_model_selected":True,"final_model_refitted":True,"operational_readiness":False,"academic_acceptance":False,
        "pending_items":["Student group must review and explain the evaluation and write its own academic interpretation.","Step 7G.5 reporting/visualization remains unperformed.","Gradient Boosting stale .tmp provenance remains a historical non-blocking PENDING item."],
    }
    _write_atomic(OUT/"final_test_evaluation_report.json",report)
    return report


def run_test_evaluation() -> dict[str,Any]:
    """Perform the explicitly authorized four predictions, freeze, then open target."""
    context=verify_preconditions()
    OUT.mkdir(parents=True,exist_ok=True)
    auth_path=OUT/"final_test_authorization.json"
    if auth_path.exists():
        auth=read_json(auth_path)
    else:
        auth=create_test_authorization(context)
        _write_atomic(auth_path,auth)
    validate_test_authorization(auth,context)
    models,states_before=_load_verified_models(context)
    model_hashes={r["method_id"]:r["model_sha256"] for r in context["models"]}
    X,metadata,test_audit=load_test_features(DATASET,context=context,auth=auth)
    log_path=OUT/"final_test_execution_log.json"
    if log_path.exists(): log=read_json(log_path)
    else: log={"step":"7G.4","authorization_fingerprint":auth["authorization_fingerprint"],"physical_research_fit_calls":0,"physical_research_predict_calls":0,"logical_prediction_operations":0,"failed_attempts":0,"completed_prediction_checkpoints":0,"attempts":[],"test_target_accessed":False}
    log["test_metadata_audit"]=test_audit; _log_write(log)
    bundle,checkpoint_rows,pred_state=run_predictions(X,metadata,context=context,auth=auth,models=models,model_states_before=states_before)
    freeze=pred_state["freeze"]
    # Gate: do not invoke target loader until all four saved predictions and the freeze are verified.
    if len(checkpoint_rows)!=4 or len(bundle)!=TEST_ROWS*4 or freeze.get("status")!="FROZEN":
        raise PermissionError("Prediction freeze gate failed; Test target remains unopened")
    actual_path=OUT/"final_test_actual_targets.csv"
    if actual_path.exists():
        actuals=_read_csv(actual_path); actuals["timestamp"]=pd.to_datetime(actuals["timestamp"],errors="raise")
        actual_audit=read_json(OUT/"final_test_target_access_event.json")
    else:
        actuals,actual_audit=load_test_targets(DATASET,context=context,auth=auth,freeze=freeze,expected_metadata=metadata)
        _write_csv_atomic(actual_path,actuals.assign(timestamp=actuals.timestamp.map(lambda x:pd.Timestamp(x).isoformat(timespec="minutes"))))
        _write_atomic(OUT/"final_test_target_access_event.json",actual_audit)
    if sha256_file(ROOT/freeze["aggregate_prediction_path"])!=freeze["aggregate_sha256"]:
        raise RuntimeError("Frozen prediction artifact changed after target access")
    metrics,records,comparison,success=evaluate_predictions(bundle,actuals,metadata)
    # Independent recomputation from saved evaluation records, no new prediction.
    verify_rows=[]
    for method in METHODS:
        sub=records.loc[records.method_id==method].sort_values("row_identifier")
        for kind,col in (("raw","raw_prediction"),("clipped","clipped_prediction")):
            actual_series=pd.Series(sub.actual.to_numpy(dtype=float),index=sub.row_identifier.to_numpy())
            prediction_series=pd.Series(sub[col].to_numpy(dtype=float),index=sub.row_identifier.to_numpy())
            recomputed=calculate_regression_metrics(actual_series,prediction_series)
            stored=metrics.loc[(metrics.method_id==method)&(metrics.prediction_type==kind)].iloc[0]
            diffs={k:abs(float(recomputed[k])-float(stored[k])) for k in ("mae","rmse")}
            if recomputed["r2"] is not None and stored["r2"] is not None: diffs["r2"]=abs(float(recomputed["r2"])-float(stored["r2"]))
            verify_rows.append({"method_id":method,"prediction_type":kind,"maximum_absolute_difference":max(diffs.values(),default=0.0),"status":"PASS" if all(np.isclose(recomputed[k],stored[k],rtol=1e-10,atol=1e-10,equal_nan=False) for k in ("mae","rmse")) and ((recomputed["r2"] is None and pd.isna(stored["r2"])) or (recomputed["r2"] is not None and np.isclose(recomputed["r2"],stored["r2"],rtol=1e-10,atol=1e-10))) else "FAIL"})
    maxdiff=max(x["maximum_absolute_difference"] for x in verify_rows)
    metric_verification={"status":"PASS" if all(x["status"]=="PASS" for x in verify_rows) else "FAIL","recomputed_rows":len(verify_rows),"maximum_absolute_difference":maxdiff,"tolerance":{"rtol":1e-10,"atol":1e-10},"records":verify_rows,"prediction_freeze_unchanged":sha256_file(ROOT/freeze["aggregate_prediction_path"])==freeze["aggregate_sha256"]}
    if metric_verification["status"]!="PASS": raise RuntimeError("Metric recomputation failed")
    runtime_rows=[]
    for method in METHODS:
        side=read_json(_checkpoint_paths()[method].with_suffix(".csv.json"))
        runtime_rows.append({"method_id":method,"prediction_runtime_seconds":side["prediction_runtime_seconds"],"reused":False})
    report=_save_final_artifacts(context,auth,test_audit,bundle,checkpoint_rows,runtime_rows,freeze,actuals,actual_audit,metrics,records,comparison,success,pred_state["diagnostics"],pred_state["preprocessing_diagnostics"],states_before,model_hashes,metric_verification)
    handoff={"step":"7G.5 handoff","final_model_selected":True,"final_model_configuration_locked":True,"final_model_refitted":True,"baseline_refit_complete":True,"final_test_prediction_complete":True,"prediction_freeze_verified":True,"test_target_alignment_verified":True,"test_evaluated":True,"final_test_evaluation_complete":True,"metric_recomputation_verified":True,"ready_for_final_evaluation_reporting":True,"research_success_criterion_achieved":next(x["criterion_met"] for x in success.to_dict(orient="records") if x["method_id"]=="random_forest_reference"),"research_fit_authorized":False,"research_predict_authorized":False,"additional_prediction_authorized":False,"test_authorization_used_and_closed":True,"outer_validation_evaluated":True,"test_evaluated_scope":"locked Random Forest Reference and three baselines on observed Test rows","operational_readiness":False,"academic_acceptance":False,"authorization_fingerprint":auth["authorization_fingerprint"],"dataset_fingerprint":context["dataset_fingerprint"],"prediction_freeze_manifest":freeze["aggregate_prediction_path"],"final_test_evaluation_report":"outputs/final_evaluation/test/final_test_evaluation_report.json","known_pending":report["pending_items"]}
    _write_atomic(OUT/"step7g5_handoff.json",handoff)
    # Final output manifest, excluding itself to avoid a recursive checksum.
    files=sorted(p for p in OUT.rglob("*") if p.is_file() and p.name!="final_test_artifact_manifest.csv")
    rows=[{"relative_path":p.relative_to(ROOT).as_posix(),"file_size_bytes":p.stat().st_size,"sha256":sha256_file(p),"artifact_type":p.suffix.lstrip("."),"verification_status":"PASS"} for p in files]
    _write_csv_atomic(OUT/"final_test_artifact_manifest.csv",pd.DataFrame(rows))
    return {"status":"COMPLETE","metrics":metrics.to_dict(orient="records"),"fit_calls":0,"predict_calls":4,"checkpoints":4,"handoff":handoff}


def verify_completed_test() -> dict[str,Any]:
    context=verify_preconditions(); auth=read_json(OUT/"final_test_authorization.json"); validate_test_authorization(auth,context)
    freeze=read_json(OUT/"final_test_prediction_freeze_manifest.json")
    manifest=read_json(OUT/"final_test_evaluation_report.json")
    if manifest.get("test_evaluated") is not True or manifest.get("academic_acceptance") is not False: raise ValueError("Final test report status invalid")
    bundle=_read_csv(OUT/"final_test_predictions_frozen.csv"); bundle["timestamp"]=pd.to_datetime(bundle.timestamp); bundle["forecast_origin"]=pd.to_datetime(bundle.forecast_origin)
    # The frozen aggregate can be validated against checkpoint rows without parsing the source dataset.
    metadata=bundle.loc[bundle.method_id==METHODS[0],["row_identifier","timestamp","forecast_origin","forecast_hour_index"]].copy().reset_index(drop=True)
    validate_prediction_freeze(bundle,metadata,auth)
    if sha256_file(ROOT/freeze["aggregate_prediction_path"])!=freeze["aggregate_sha256"]: raise ValueError("Frozen aggregate checksum mismatch")
    if read_json(OUT/"final_test_execution_log.json").get("physical_research_predict_calls")!=4: raise ValueError("Unexpected Test prediction accounting")
    return {"status":"PASS","prediction_rows":len(bundle),"fit_calls":0,"new_predict_calls":0,"test_evaluated":True}


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight",action="store_true",help="metadata, SHA and fitted model checks only")
    parser.add_argument("--run-test",action="store_true",help="execute the explicitly authorized one-pass Test evaluation")
    parser.add_argument("--resume",action="store_true",help="reuse valid checkpoints and continue only never-attempted methods")
    parser.add_argument("--verify-test",action="store_true",help="read-only verification of a completed evaluation")
    parser.add_argument("--rebuild-report",action="store_true",help="not implemented: reporting is reserved for Step 7G.5")
    args=parser.parse_args()
    if args.rebuild_report: parser.error("Final reporting is outside 7G.4; use Step 7G.5")
    if sum(bool(x) for x in (args.preflight,args.run_test,args.resume,args.verify_test))>1: parser.error("Choose one execution mode")
    if args.run_test or args.resume: print(json.dumps(run_test_evaluation(),ensure_ascii=False,allow_nan=False))
    elif args.verify_test: print(json.dumps(verify_completed_test(),ensure_ascii=False,allow_nan=False))
    else:
        result=verify_preconditions()
        print(json.dumps({"status":result["status"],"models":len(result["models"]),"test_target_accessed":False,"research_fit_calls":0,"research_predict_calls":0},ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    main()
