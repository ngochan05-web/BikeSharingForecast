"""Authorized final refit on the locked Development Set (Step 7G.3).

This runner deliberately has no prediction or Test-loading route. Research
execution requires a separately recorded, fingerprinted authorization.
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
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.utils.validation import check_is_fitted

from src.baselines import GlobalMeanRegressor, HourlyMeanRegressor, HourWorkingdayMeanRegressor
from src.cv_feature_engineering import CV_RAW_FEATURES, validate_cv_raw_features
from src.final_refit_pipeline import build_final_random_forest_pipeline, validate_method_inputs
from src.final_refit_protocol import inspect_tree_preprocessing_contract, validate_handoff, validate_lock, validate_features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/final_evaluation/refit"
METHODS = ("global_mean", "hourly_mean", "hour_workingday_mean", "random_forest_reference")
DATASET = ROOT / "data/processed/hour_cleaned.csv"
LOCK = ROOT / "outputs/model_selection/final_selection/final_model_configuration_lock.json"
SCHEMA = ROOT / "outputs/cross_validation/cv_feature_schema_confirmed.json"
SELECTION_HANDOFF = ROOT / "outputs/model_selection/acceptance/step7g_handoff.json"
PREP_HANDOFF = ROOT / "outputs/final_evaluation/preparation/step7g2_handoff.json"
PIPELINE_HANDOFF = ROOT / "outputs/final_evaluation/pipeline_preparation/step7g3_handoff.json"
PREPARATION_REPORT = ROOT / "outputs/final_evaluation/pipeline_preparation/final_pipeline_preparation_report.json"
SHA_RECON = ROOT / "outputs/model_selection/final_selection/correction_provenance/final_model_selection_7f3_sha_count_reconciliation.json"
TMP_AUDIT = ROOT / "outputs/cross_validation/gradient_boosting/corrections/7e5_1/gradient_boosting_tmp_file_investigation.json"
EXPECTED_DATASET_SHA = "e9214426e557b2696f76a13d94da75d1e30284c0a52a364b68e1dc96b1b835c1"
EXPECTED_DEV_ROWS = 13_915
DEV_START = pd.Timestamp("2011-01-01 00:00:00")
DEV_END = pd.Timestamp("2012-08-07 23:00:00")
RAW_COLUMNS = list(CV_RAW_FEATURES)
ALLOWED_COLUMNS = ["instant", "timestamp", *RAW_COLUMNS, "cnt"]
FORBIDDEN_FEATURES = {"cnt", "casual", "registered", "instant", "yr", "timestamp", "dteday", "is_rush_hour", "is_nonworking_peak"}


def canonical_fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    def reject(token: str) -> None:
        raise ValueError(f"Strict JSON rejects {token}")
    value = json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=reject)
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def classify_selection_state(selection_handoff: dict[str, Any], synthetic_report: dict[str, Any], synthetic_handoff: dict[str, Any], lock: dict[str, Any]) -> dict[str, str]:
    """Keep research selection separate from synthetic-only status fields."""
    if selection_handoff.get("final_model_selected") is not True or selection_handoff.get("locked_method_id") != lock.get("selected_method_id"):
        raise ValueError("Canonical research selection handoff conflicts with lock")
    if synthetic_report.get("scope") != "synthetic_only" or synthetic_report.get("final_model_selected") is not False:
        raise ValueError("Synthetic report scope/state is inconsistent")
    if synthetic_handoff.get("final_model_selected") is not False:
        raise ValueError("Synthetic handoff state is inconsistent")
    return {"classification": "B_SYNTHETIC_SCOPE_LOCAL_STATE", "research_state": "selected_and_locked", "synthetic_state": "no research selection occurred in 7G.2 synthetic run"}


def read_scoped_development_frame(path: Path, *, expected_sha256: str, expected_rows: int, start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series]:
    """Hash whole file for identity, then parse only an approved row/column prefix."""
    if sha256_file(path) != expected_sha256:
        raise ValueError("Dataset fingerprint mismatch before scoped parse")
    header = pd.read_csv(path, nrows=0).columns.tolist()
    if not set(ALLOWED_COLUMNS).issubset(header):
        raise ValueError(f"Required Development columns missing: {sorted(set(ALLOWED_COLUMNS)-set(header))}")
    frame = pd.read_csv(path, usecols=ALLOWED_COLUMNS, nrows=expected_rows, parse_dates=["timestamp"])
    if len(frame) != expected_rows:
        raise ValueError(f"Development row count mismatch: {len(frame)}")
    timestamps = pd.to_datetime(frame["timestamp"], errors="raise")
    if timestamps.isna().any() or timestamps.duplicated().any() or not timestamps.is_monotonic_increasing:
        raise ValueError("Development timestamps must be valid, unique, and chronological")
    if timestamps.iloc[0] != start or timestamps.iloc[-1] != end or (timestamps > end).any():
        raise ValueError("Parsed rows do not exactly match the Development time boundaries")
    if frame["instant"].isna().any() or frame["instant"].duplicated().any():
        raise ValueError("Development row identifiers are missing or duplicated")
    ids = pd.to_numeric(frame["instant"], errors="raise")
    values = ids.to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise ValueError("Development row identifiers must be finite integers")
    frame["instant"] = ids.astype("int64")
    return frame, timestamps


def _load_preflight() -> dict[str, Any]:
    selection_handoff = read_json(SELECTION_HANDOFF)
    prep_handoff = read_json(PREP_HANDOFF)
    synthetic_handoff = read_json(PIPELINE_HANDOFF)
    prep_report = read_json(PREPARATION_REPORT)
    lock = read_json(LOCK)
    schema = read_json(SCHEMA)
    reconciliation = read_json(SHA_RECON)
    tmp_audit = read_json(TMP_AUDIT)
    errors = []
    errors.extend(validate_handoff(selection_handoff))
    errors.extend(validate_lock(lock))
    errors.extend(validate_features(schema, lock))
    selection_resolution = None
    try:
        selection_resolution = classify_selection_state(prep_handoff, prep_report, synthetic_handoff, lock)
        if synthetic_handoff.get("ready_for_final_refit_authorization_review") is not True:
            errors.append("7G.2 synthetic handoff is not ready for authorization review")
    except ValueError as exc:
        errors.append(str(exc))
    if prep_handoff.get("technical_blockers") != []:
        errors.append("7G.2 handoff has technical blockers")
    if reconciliation.get("historical_source_files_currently_match_snapshots") is not True or reconciliation.get("historical_after_unexpected_modified_count") != 0 or reconciliation.get("historical_after_missing_count") != 0:
        errors.append("7F.3 historical SHA reconciliation is not clean")
    if reconciliation.get("classification") != "reporting_metadata_count_error":
        errors.append("7F.3 SHA discrepancy lacks the verified metadata-only classification")
    preproc = inspect_tree_preprocessing_contract()
    if preproc.get("fingerprint") != "191a8bebbfba15171995fd6fd75d59c351a6432882bcd16390355269998f85a4":
        errors.append("tree preprocessing fingerprint differs from the reviewed 7G.2 fingerprint")
    feature_contract = read_json(ROOT / "outputs/final_evaluation/preparation/final_evaluation_feature_contract.json")
    if feature_contract.get("preprocessing", {}).get("fingerprint") != preproc.get("fingerprint"):
        errors.append("actual preprocessing factory does not match the saved feature contract")
    if lock.get("dataset_fingerprint") != EXPECTED_DATASET_SHA:
        errors.append("locked dataset fingerprint does not match expected dataset identity")
    if tmp_audit.get("classification") != "PENDING_NONBLOCKING_SUPERSEDED_PARTIAL_ATTEMPT_LOG":
        errors.append("known GB .tmp provenance status unexpectedly changed")
    if tmp_audit.get("sha256") != sha256_file(ROOT / tmp_audit.get("path", "")):
        errors.append("known GB .tmp checksum does not match its historical audit")
    prep_exec = prep_report.get("research_execution_accounting", {})
    if prep_exec.get("research_fit_calls") != 0 or prep_exec.get("research_predict_calls") != 0 or prep_exec.get("research_dataset_parsed") is not False:
        errors.append("7G.2 must remain synthetic-only with zero research execution")
    if not DATASET.is_file():
        errors.append("processed dataset is missing")
    else:
        dataset_sha = sha256_file(DATASET)
        if dataset_sha != lock.get("dataset_fingerprint"):
            errors.append("processed dataset fingerprint mismatch")
    if errors:
        raise RuntimeError("7G.3 preflight blocked: " + "; ".join(errors))
    return {
        "selection_handoff": selection_handoff,
        "prep_handoff": prep_handoff,
        "synthetic_handoff": synthetic_handoff,
        "prep_report": prep_report,
        "lock": lock,
        "schema": schema,
        "reconciliation": reconciliation,
        "tmp_audit": tmp_audit,
        "preprocessing": preproc,
        "dataset_sha256": sha256_file(DATASET),
        "research_selection_state": "selected_and_locked",
        "selection_state_resolution": selection_resolution,
        "synthetic_false_selection_state_interpretation": "scope-local synthetic report; canonical research handoff and lock both say selected",
        "preflight_status": "PASS",
    }


def build_confirmed_protocol(preflight: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": "7G.3 protocol confirmation",
        "confirmation_source": "User's current 7G.3 request, stating the group reviewed and confirmed the listed protocol decisions",
        "confirmation_provenance": "conversation instruction; no names or signatures inferred",
        "development_rows": EXPECTED_DEV_ROWS,
        "development_scope": "outer-train + outer-validation; 2011-01-01 00:00 through 2012-08-07 23:00",
        "methods": list(METHODS),
        "selected_model": "random_forest_reference",
        "configuration_fingerprint": preflight["lock"]["configuration_fingerprint"],
        "feature_schema_fingerprint": preflight["lock"]["feature_schema_fingerprint"],
        "preprocessing_fingerprint": preflight["preprocessing"]["fingerprint"],
        "metric_policy": {"primary": "MAE", "secondary": ["RMSE", "R2"], "clipping": "max(0, raw_prediction)", "round_before_metrics": False},
        "success_criterion": "20% MAE reduction versus Development-fitted Hourly Mean; evaluation deferred to separately authorized Test evaluation",
        "weather_limitation": "retrospective observed weather; not verified forecast weather available at operational forecast origin",
        "chronology": "preserve the locked chronological Development membership; no imputation of missing hours",
        "separate_test_authorization": True,
        "protocol_confirmed": True,
        "academic_acceptance": False,
    }


def build_authorization(protocol: dict[str, Any], preflight: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "authorization_type": "7G.3 final refit research execution",
        "authorization_source": "explicit user authorization in the current 7G.3 request",
        "authorized": True,
        "research_execution_authorized": True,
        "final_refit_authorized": True,
        "scope": "fit three baselines and the locked Random Forest Reference on Development rows only",
        "method_ids": list(METHODS),
        "max_research_fit_calls": 4,
        "max_research_predict_calls": 0,
        "test_feature_or_target_access": False,
        "test_evaluation_authorized": False,
        "retry_authorized": False,
        "academic_acceptance": False,
        "protocol_fingerprint": canonical_fingerprint(protocol),
        "configuration_fingerprint": preflight["lock"]["configuration_fingerprint"],
        "preprocessing_fingerprint": preflight["preprocessing"]["fingerprint"],
        "dataset_fingerprint": preflight["dataset_sha256"],
    }
    return {**payload, "authorization_fingerprint": canonical_fingerprint(payload)}


def record_group_confirmation() -> dict[str, Any]:
    """Persist the explicit decisions and one-use refit authorization in this request."""
    preflight = _load_preflight()
    if (OUT / "final_refit_protocol_confirmed.json").exists() or (OUT / "final_refit_authorization.json").exists():
        raise FileExistsError("Refusing to overwrite a previous protocol confirmation or authorization")
    protocol = build_confirmed_protocol(preflight)
    authorization = build_authorization(protocol, preflight)
    OUT.mkdir(parents=True, exist_ok=True)
    write_json_atomic(OUT / "final_refit_protocol_confirmed.json", protocol)
    write_json_atomic(OUT / "final_refit_authorization.json", authorization)
    return {"protocol": protocol, "authorization": authorization}


def validate_authorization(auth: dict[str, Any], protocol: dict[str, Any], preflight: dict[str, Any]) -> None:
    fingerprint = auth.get("authorization_fingerprint")
    payload = {k: v for k, v in auth.items() if k != "authorization_fingerprint"}
    if fingerprint != canonical_fingerprint(payload):
        raise PermissionError("Refit authorization fingerprint mismatch")
    exact = {
        "authorized": True,
        "research_execution_authorized": True,
        "final_refit_authorized": True,
        "method_ids": list(METHODS),
        "max_research_fit_calls": 4,
        "max_research_predict_calls": 0,
        "test_feature_or_target_access": False,
        "test_evaluation_authorized": False,
        "retry_authorized": False,
        "academic_acceptance": False,
        "protocol_fingerprint": canonical_fingerprint(protocol),
        "configuration_fingerprint": preflight["lock"]["configuration_fingerprint"],
        "preprocessing_fingerprint": preflight["preprocessing"]["fingerprint"],
        "dataset_fingerprint": preflight["dataset_sha256"],
    }
    if any(auth.get(k) != v for k, v in exact.items()):
        raise PermissionError("Refit authorization scope does not match the current confirmed protocol")


def load_development_data(preflight: dict[str, Any], auth: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, dict[str, Any]]:
    """Parse only the first locked Development rows and approved columns."""
    if sha256_file(DATASET) != preflight["dataset_sha256"]:
        raise RuntimeError("Dataset changed after preflight; refusing to parse")
    header = pd.read_csv(DATASET, nrows=0).columns.tolist()
    if not set(ALLOWED_COLUMNS).issubset(header):
        raise ValueError(f"Required Development columns missing: {sorted(set(ALLOWED_COLUMNS)-set(header))}")
    frame = pd.read_csv(DATASET, usecols=ALLOWED_COLUMNS, nrows=EXPECTED_DEV_ROWS, parse_dates=["timestamp"])
    if len(frame) != EXPECTED_DEV_ROWS:
        raise ValueError(f"Development row count mismatch: {len(frame)}")
    timestamps = pd.to_datetime(frame["timestamp"], errors="raise")
    if timestamps.isna().any() or timestamps.duplicated().any() or not timestamps.is_monotonic_increasing:
        raise ValueError("Development timestamps must be valid, unique, and chronological")
    if timestamps.iloc[0] != DEV_START or timestamps.iloc[-1] != DEV_END or (timestamps > DEV_END).any():
        raise ValueError("Parsed rows do not exactly match the Development time boundaries")
    if frame["instant"].isna().any() or frame["instant"].duplicated().any():
        raise ValueError("Development row identifiers are missing or duplicated")
    ids = pd.to_numeric(frame["instant"], errors="raise")
    if not np.isfinite(ids.to_numpy(dtype=float)).all() or not np.equal(ids.to_numpy(dtype=float), np.floor(ids.to_numpy(dtype=float))).all():
        raise ValueError("Development row identifiers must be finite integers")
    frame["instant"] = ids.astype("int64")
    X = frame.loc[:, RAW_COLUMNS].copy(deep=True)
    y = frame["cnt"].copy(deep=True).astype("float64")
    X.index = pd.RangeIndex(len(X))
    y.index = X.index
    metadata = pd.DataFrame({
        "row_identifier": frame["instant"].to_numpy(dtype=np.int64),
        "timestamp": timestamps.to_numpy(),
        "forecast_origin": timestamps.dt.normalize().to_numpy(),
        "forecast_hour_index": timestamps.dt.hour.to_numpy(dtype=np.int64),
    }, index=X.index)
    validate_cv_raw_features(X)
    validate_method_inputs(X, metadata, y)
    if set(X.columns) & FORBIDDEN_FEATURES:
        raise ValueError("Target, metadata, or excluded feature leaked into model inputs")
    if not np.isfinite(y.to_numpy()).all() or (y < 0).any():
        raise ValueError("Development target must be finite and nonnegative")
    records = [(int(rid), pd.Timestamp(ts).isoformat(timespec="minutes")) for rid, ts in zip(metadata["row_identifier"], metadata["timestamp"], strict=True)]
    membership = {"rows": len(records), "start": timestamps.iloc[0].isoformat(sep=" ", timespec="minutes"), "end": timestamps.iloc[-1].isoformat(sep=" ", timespec="minutes"), "row_identifiers_unique": True, "timestamps_unique_chronological": True, "membership_fingerprint": canonical_fingerprint(records)}
    audit = {
        "dataset_path": "data/processed/hour_cleaned.csv",
        "dataset_fingerprint_verified_before_parse": preflight["dataset_sha256"],
        "parser": "pandas.read_csv(usecols=approved Development columns, nrows=13915, parse_dates=['timestamp'])",
        "rows_materialized": int(len(frame)),
        "columns_materialized": list(frame.columns),
        "development_target_accessed": True,
        "outer_validation_rows_are_part_of_confirmed_development": True,
        "test_rows_parsed": False,
        "test_features_materialized": False,
        "test_target_materialized": False,
        "test_target_accessed": False,
        "test_evaluated": False,
        "dataset_bytes_hashed_in_full_for_identity_only": True,
        "membership": membership,
        "authorization_fingerprint": auth["authorization_fingerprint"],
    }
    return X, y, metadata, audit


def _model_configuration(method_id: str, preflight: dict[str, Any]) -> dict[str, Any]:
    registry = {x["method_id"]: x for x in preflight["prep_report"].get("input_handoff", {}).get("checks", [])}
    if method_id == "random_forest_reference":
        return dict(preflight["lock"]["estimator_configuration"])
    return {"estimator": method_id, "fit_scope": "development_only", "profile": "group means fitted from Development target"}


def _baseline_state(estimator: Any, method_id: str) -> dict[str, Any]:
    if method_id == "global_mean":
        return {"global_mean": float(estimator.global_mean_), "n_features_in": int(estimator.n_features_in_)}
    if method_id == "hourly_mean":
        return {"global_mean": float(estimator.global_mean_), "hour_group_count": len(estimator.hour_mean_), "hour_counts": {str(k): int(v) for k, v in estimator.hour_count_.items()}, "hour_means": {str(k): float(v) for k, v in estimator.hour_mean_.items()}}
    return {"global_mean": float(estimator.global_mean_), "hour_group_count": len(estimator.hour_mean_), "hour_workingday_group_count": len(estimator.group_mean_), "hour_counts": {str(k): int(v) for k, v in estimator.hour_count_.items()}, "hour_means": {str(k): float(v) for k, v in estimator.hour_mean_.items()}, "group_counts": {f"{h}_{w}": int(v) for (h, w), v in estimator.group_count_.items()}, "group_means": {f"{h}_{w}": float(v) for (h, w), v in estimator.group_mean_.items()}, "fallback_order": ["hour_workingday", "hourly", "global"]}


def _rf_diagnostics(estimator: Any, X: pd.DataFrame) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    fitted_check = check_is_fitted(estimator)
    rf = estimator.named_steps["regressor"]
    preprocessing_pipeline = estimator.named_steps["preprocessing"]
    engineer = preprocessing_pipeline.named_steps["feature_engineering"]
    transformer = preprocessing_pipeline.named_steps["preprocessor"]
    engineered = engineer.transform(X)
    matrix = transformer.transform(engineered)
    names = transformer.get_feature_names_out()
    importances = np.asarray(rf.feature_importances_, dtype=np.float64)
    if matrix.shape[1] != len(names) or len(names) != len(importances):
        raise RuntimeError("Fitted transformed feature names and importances are not aligned")
    if matrix.shape[0] != len(X) or not np.isfinite(importances).all():
        raise RuntimeError("Development-only transformed matrix or importances are invalid")
    trees = list(np.asarray(rf.estimators_, dtype=object).ravel())
    depths = np.asarray([tree.tree_.max_depth for tree in trees], dtype=np.float64)
    nodes = np.asarray([tree.tree_.node_count for tree in trees], dtype=np.float64)
    leaves = np.asarray([tree.tree_.n_leaves for tree in trees], dtype=np.float64)
    cats = transformer.named_transformers_["categorical"].categories_
    diag = {
        "n_estimators": int(rf.n_estimators), "n_estimators_fitted": int(len(trees)),
        "n_features_in": int(rf.n_features_in_), "transformed_feature_count": int(matrix.shape[1]),
        "transformed_rows": int(matrix.shape[0]), "matrix_type": type(matrix).__name__,
        "matrix_dtype": str(matrix.dtype), "matrix_finite": bool(np.isfinite(matrix.data if hasattr(matrix, "data") and hasattr(matrix, "indptr") else matrix).all()),
        "feature_importance_sum": float(importances.sum()), "tree_depth_min": int(depths.min()),
        "tree_depth_max": int(depths.max()), "tree_depth_mean": float(depths.mean()),
        "tree_node_count_min": int(nodes.min()), "tree_node_count_max": int(nodes.max()),
        "tree_node_count_mean": float(nodes.mean()), "tree_leaf_count_min": int(leaves.min()),
        "tree_leaf_count_max": int(leaves.max()), "tree_leaf_count_mean": float(leaves.mean()),
        "random_state": int(rf.random_state), "encoder_handle_unknown": transformer.named_transformers_["categorical"].handle_unknown,
        "encoder_categories": {str(name): [str(v) for v in values.tolist()] for name, values in zip(transformer.transformers_[0][2], cats, strict=True)},
        "feature_names_count": int(len(names)), "fitted_state_verified": fitted_check is None,
        "diagnostic_scope": "Development-only transform/fitted attributes; no predict",
    }
    raw_groups = [*CV_RAW_FEATURES, "hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend", "day_period", "hour_workingday"]
    raw_groups.sort(key=len, reverse=True)
    names_rows = []
    for i, (name, imp) in enumerate(zip(names, importances, strict=True)):
        name = str(name)
        source_feature = next((feature for feature in raw_groups if name == f"numerical__{feature}" or name == f"binary__{feature}" or name.startswith(f"categorical__{feature}_")), None)
        if source_feature is None:
            raise RuntimeError(f"Could not map transformed importance to a source feature: {name}")
        names_rows.append({"transformed_feature_index": i, "transformed_feature_name": name, "source_feature": source_feature, "importance": float(imp), "scope": "development_refit"})
    trees_rows = [{"tree_index": i, "depth": int(tree.tree_.max_depth), "node_count": int(tree.tree_.node_count), "leaf_count": int(tree.tree_.n_leaves), "scope": "development_refit"} for i, tree in enumerate(trees)]
    return diag, names_rows, trees_rows


def _persist_research(estimator: Any, method_id: str, metadata: dict[str, Any]) -> dict[str, Any]:
    model_dir = OUT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{method_id}.joblib"
    meta_path = model_dir / f"{method_id}.json"
    if model_path.exists() or meta_path.exists():
        raise FileExistsError(f"Refusing to overwrite research model artifact for {method_id}")
    temp_model = model_dir / f".{method_id}.{uuid.uuid4().hex}.tmp"
    temp_meta = model_dir / f".{method_id}.{uuid.uuid4().hex}.json.tmp"
    try:
        joblib.dump(estimator, temp_model)
        digest = sha256_file(temp_model)
        model_meta = {**metadata, "model_sha256": digest, "model_file": model_path.name, "complete": True}
        temp_meta.write_text(json.dumps(model_meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temp_model, model_path)
        os.replace(temp_meta, meta_path)
    except Exception:
        temp_model.unlink(missing_ok=True)
        temp_meta.unlink(missing_ok=True)
        raise
    return {"model_path": str(model_path.relative_to(ROOT)), "metadata_path": str(meta_path.relative_to(ROOT)), "model_sha256": digest, "metadata_sha256": sha256_file(meta_path), "size_bytes": model_path.stat().st_size}


def _state_after_load(estimator: Any, method_id: str, X: pd.DataFrame) -> dict[str, Any]:
    check_is_fitted(estimator)
    return _baseline_state(estimator, method_id) if method_id != "random_forest_reference" else _rf_diagnostics(estimator, X)[0]


def verify_completed_checkpoints() -> dict[str, Any]:
    """Verify the four research artifacts without parsing data or calling fit/predict."""
    preflight = _load_preflight()
    protocol = read_json(OUT / "final_refit_protocol_confirmed.json")
    auth = read_json(OUT / "final_refit_authorization.json")
    validate_authorization(auth, protocol, preflight)
    records = []
    for method in METHODS:
        checkpoint_path = OUT / "checkpoints" / f"{method}.json"
        checkpoint = read_json(checkpoint_path)
        if checkpoint.get("method_id") != method or checkpoint.get("artifact_scope") != "research" or checkpoint.get("completion_status") != "COMPLETE":
            raise ValueError(f"Invalid or incomplete research checkpoint: {method}")
        expected = {
            "configuration_fingerprint": preflight["lock"]["configuration_fingerprint"] if method == "random_forest_reference" else canonical_fingerprint({"method": method, "scope": "development"}),
            "dataset_fingerprint": preflight["dataset_sha256"],
            "feature_schema_fingerprint": preflight["lock"]["feature_schema_fingerprint"],
            "authorization_fingerprint": auth["authorization_fingerprint"],
        }
        if any(checkpoint.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Research checkpoint fingerprint mismatch: {method}")
        model_path = (ROOT / checkpoint["model_artifact"]).resolve()
        if model_path.parent != (OUT / "models").resolve() or sha256_file(model_path) != checkpoint.get("model_sha256"):
            raise ValueError(f"Research model checksum or path mismatch: {method}")
        meta_path = model_path.with_suffix(".json")
        metadata = read_json(meta_path)
        if metadata.get("complete") is not True or metadata.get("artifact_scope") != "research" or metadata.get("method_id") != method:
            raise ValueError(f"Research model metadata mismatch: {method}")
        if metadata.get("authorization_fingerprint") != auth["authorization_fingerprint"] or metadata.get("development_membership_fingerprint") != checkpoint.get("development_membership_fingerprint"):
            raise ValueError(f"Research model provenance mismatch: {method}")
        if canonical_fingerprint({"method_id": method, "state": metadata.get("fitted_state"), "sha256": checkpoint["model_sha256"]}) != checkpoint.get("payload_digest"):
            raise ValueError(f"Research checkpoint payload digest mismatch: {method}")
        estimator = joblib.load(model_path)
        check_is_fitted(estimator)
        if method == "random_forest_reference":
            rf = estimator.named_steps["regressor"]
            config = dict(preflight["lock"]["estimator_configuration"]); config.pop("estimator", None)
            actual = rf.get_params(deep=False)
            if any(actual.get(k) != v for k, v in config.items()) or int(rf.n_estimators) != 100:
                raise ValueError("Loaded fitted Random Forest parameters differ from the lock")
            if int(rf.n_features_in_) != int(metadata["fitted_state"]["n_features_in"]):
                raise ValueError("Loaded Random Forest feature dimension differs from its fitted metadata")
            transformer = estimator.named_steps["preprocessing"].named_steps["preprocessor"]
            encoder = transformer.named_transformers_["categorical"]
            category_state = {str(name): [str(v) for v in values.tolist()] for name, values in zip(transformer.transformers_[0][2], encoder.categories_, strict=True)}
            if category_state != metadata["fitted_state"]["encoder_categories"]:
                raise ValueError("Loaded encoder categories differ from persisted fitted metadata")
        else:
            actual_state = _baseline_state(estimator, method)
            if actual_state != metadata.get("fitted_state"):
                raise ValueError(f"Loaded baseline state differs from persisted metadata: {method}")
        records.append({"method_id": method, "checkpoint_path": str(checkpoint_path.relative_to(ROOT)), "status": "PASS", "model_sha256": checkpoint["model_sha256"], "fitted_state_verified": True})
    if len(records) != 4:
        raise RuntimeError("Expected exactly four verified research checkpoints")
    return {"status": "PASS", "checkpoint_count": len(records), "fit_calls": 0, "predict_calls": 0, "records": records}


def finalize_artifacts(result: dict[str, Any]) -> dict[str, Any]:
    """Create report, completion handoff and source manifest from verified refit evidence."""
    preflight = result["preflight"]
    execution = result["execution"]
    verification = verify_completed_checkpoints()
    if execution["physical_research_fit_calls"] != 4 or execution["physical_research_predict_calls"] != 0 or verification["status"] != "PASS":
        raise RuntimeError("Required 7G.3 completion conditions are not met")
    config = {"selected_method_id": "random_forest_reference", "configuration": preflight["lock"]["estimator_configuration"], "configuration_fingerprint": preflight["lock"]["configuration_fingerprint"], "feature_schema_fingerprint": preflight["lock"]["feature_schema_fingerprint"], "preprocessing_fingerprint": preflight["preprocessing"]["fingerprint"], "dataset_fingerprint": preflight["dataset_sha256"], "development_membership_fingerprint": result["data_access_audit"]["membership"]["membership_fingerprint"], "refit_scope": "Development only", "research_prediction_calls": 0, "test_evaluation_authorized": False, "academic_acceptance": False}
    write_json_atomic(OUT / "final_refit_configuration.json", config)
    write_json_atomic(OUT / "final_refit_persistence_verification.json", {"status": "PASS", "method_count": 4, "records": verification["records"], "verification_mode": "checksum + provenance + fitted-state attributes; no prediction"})
    attempt_rows = result["fit_rows"]
    report = {
        "step": "7G.3", "final_refit_complete": True, "technical_completion": True,
        "input_handoff": {"selected_method_id": "random_forest_reference", "source_7g2_handoff": "outputs/final_evaluation/preparation/step7g2_handoff.json", "canonical_selection_handoff": "outputs/model_selection/acceptance/step7g_handoff.json", "synthetic_status_reconciliation": "7G.2 preparation report is synthetic_only; its final_model_selected=false is scope-local. Canonical 7G.2 handoff and 7F.5 lock both confirm the research selection."},
        "historical_provenance": {"7f3_sha_reconciliation": preflight["reconciliation"], "gb_tmp_status": preflight["tmp_audit"]["classification"]},
        "protocol": result["protocol"], "authorization": result["authorization"],
        "dataset_fingerprint": preflight["dataset_sha256"], "development_membership": result["data_access_audit"]["membership"],
        "data_access_audit": result["data_access_audit"], "fit_accounting": execution,
        "method_fit_summaries": attempt_rows, "baseline_profiles_path": "outputs/final_evaluation/refit/final_refit_baseline_profiles.csv",
        "random_forest_diagnostics_path": "outputs/final_evaluation/refit/final_refit_random_forest_diagnostics.csv",
        "preprocessing_diagnostics_path": "outputs/final_evaluation/refit/final_refit_preprocessing_diagnostics.csv",
        "persistence_verification": verification, "checkpoint_inventory": result["checkpoint_rows"],
        "resume_verification": {"status": verification["status"], "new_fit_calls": 0, "new_predict_calls": 0},
        "integrity_checks": [{"check_id": k, "status": s, "evidence": ev} for k, s, ev in result["checks"]],
        "test_protection": {"test_rows_parsed": False, "test_features_loaded": False, "test_target_accessed": False, "test_prediction_count": 0, "test_metrics_created": False, "test_evaluation_authorized": False},
        "research_execution_accounting": {"logical_fit_operations": 4, "physical_research_fit_calls": 4, "physical_research_predict_calls": 0, "failed_attempts": 0, "completed_checkpoints": 4, "retry_authorized": False},
        "academic_acceptance": False, "operational_readiness": False,
        "known_limitations": ["Outer validation was used at Step 6 and is not untouched.", "Temporal CV tuning has selection bias.", "Observed weather is not a verified forecast available at operational origin.", "Gap=0 relies on the group's label-availability assumption.", "The 18-feature schema is not final academic feature selection.", "UCI Capital Bikeshare is Washington, D.C. 2011–2012 and does not validate Vietnam or 2026–2028.", "Missing hours were not imputed.", "Final Test has not been evaluated."],
        "pending_items": ["Student group must independently inspect and explain the code and artifacts.", "Academic acceptance remains with the student group.", "Gradient Boosting stale .tmp provenance remains a non-blocking PENDING item."],
    }
    handoff = {"step": "7G.4 handoff", "final_model_selected": True, "final_model_configuration_locked": True, "protocol_confirmed": True, "final_refit_complete": True, "final_model_refitted": True, "baseline_refit_complete": True, "research_model_persistence_verified": True, "checkpoint_resume_verified": True, "ready_for_test_authorization_review": True, "ready_for_test_execution": False, "test_evaluation_authorized": False, "test_evaluated": False, "operational_readiness": False, "academic_acceptance": False, "final_refit_authorization_used_and_closed": True, "additional_fit_authorized": False, "configuration_fingerprint": preflight["lock"]["configuration_fingerprint"], "dataset_fingerprint": preflight["dataset_sha256"], "development_membership_fingerprint": result["data_access_audit"]["membership"]["membership_fingerprint"], "protected_artifacts_for_7g4": ["outputs/final_evaluation/refit/models/", "outputs/final_evaluation/refit/checkpoints/", "outputs/final_evaluation/refit/final_refit_authorization.json", "outputs/final_evaluation/refit/final_refit_protocol_confirmed.json", "outputs/final_evaluation/refit/final_refit_report.json"], "known_pending": ["academic acceptance", "GB stale .tmp provenance"]}
    write_json_atomic(OUT / "step7g4_handoff.json", handoff)
    generated = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "final_refit_artifact_manifest.csv")
    report["artifact_inventory"] = {"manifest_path": "outputs/final_evaluation/refit/final_refit_artifact_manifest.csv", "manifest_rows_excluding_manifest_self": len(generated), "manifest_self_checksum_excluded": True}
    write_json_atomic(OUT / "final_refit_report.json", report)
    generated = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "final_refit_artifact_manifest.csv")
    manifest = []
    for path in generated:
        rel = path.relative_to(ROOT).as_posix()
        group = "model" if "/models/" in rel else ("checkpoint" if "/checkpoints/" in rel else "reporting")
        manifest.append({"relative_path": rel, "artifact_group": group, "artifact_type": path.suffix.lstrip("."), "checkpoint_id": path.stem if group == "checkpoint" else "", "file_size_bytes": path.stat().st_size, "sha256": sha256_file(path), "verification_status": "PASS", "notes": "source artifact checksum; manifest does not hash itself"})
    _write_csv(OUT / "final_refit_artifact_manifest.csv", manifest)
    return {"report": report, "handoff": handoff, "manifest_rows": len(manifest), "persistence_verification": verification}


def refresh_reporting_manifest(*, verification_results: dict[str, Any]) -> int:
    """Update read-only verification metadata and rebuild hashes without fitting/predicting."""
    if verify_completed_checkpoints()["status"] != "PASS":
        raise RuntimeError("Refusing metadata refresh: checkpoint verification failed")
    report_path = OUT / "final_refit_report.json"
    report = read_json(report_path)
    if report.get("step") != "7G.3" or report.get("research_execution_accounting", {}).get("physical_research_fit_calls") != 4:
        raise RuntimeError("Refusing metadata refresh: unexpected report scope/accounting")
    report["verification_results"] = verification_results
    report["artifact_inventory"] = {"manifest_path": "outputs/final_evaluation/refit/final_refit_artifact_manifest.csv", "manifest_rows_excluding_manifest_self": len([p for p in OUT.rglob("*") if p.is_file() and p.name != "final_refit_artifact_manifest.csv"]), "manifest_self_checksum_excluded": True}
    write_json_atomic(report_path, report)
    generated = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "final_refit_artifact_manifest.csv")
    manifest = []
    for path in generated:
        rel = path.relative_to(ROOT).as_posix()
        group = "model" if "/models/" in rel else ("checkpoint" if "/checkpoints/" in rel else "reporting")
        manifest.append({"relative_path": rel, "artifact_group": group, "artifact_type": path.suffix.lstrip("."), "checkpoint_id": path.stem if group == "checkpoint" else "", "file_size_bytes": path.stat().st_size, "sha256": sha256_file(path), "verification_status": "PASS", "notes": "source artifact checksum; manifest does not hash itself"})
    _write_csv(OUT / "final_refit_artifact_manifest.csv", manifest)
    return len(manifest)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to create empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_refit() -> dict[str, Any]:
    """Execute exactly four authorized fits; never predict or load Test rows."""
    preflight = _load_preflight()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = read_json(OUT / "final_refit_protocol_confirmed.json")
    auth = read_json(OUT / "final_refit_authorization.json")
    validate_authorization(auth, protocol, preflight)
    if protocol.get("protocol_confirmed") is not True or protocol.get("academic_acceptance") is not False:
        raise PermissionError("Protocol is not confirmed or academic state was altered")
    if (OUT / "final_refit_execution_log.json").exists():
        raise FileExistsError("Execution log already exists; this runner will not repeat or retry the research fits")
    X, y, metadata, data_audit = load_development_data(preflight, auth)
    dataset_sha_after = sha256_file(DATASET)
    if dataset_sha_after != preflight["dataset_sha256"]:
        raise RuntimeError("Processed dataset changed during Development loading")
    records = []
    for method in METHODS:
        config = preflight["lock"]["estimator_configuration"] if method == "random_forest_reference" else {"estimator": method, "fit_scope": "development_only"}
        fp = preflight["lock"]["configuration_fingerprint"] if method == "random_forest_reference" else canonical_fingerprint({"method": method, "scope": "development"})
        records.append({"method_id": method, "configuration": config, "configuration_fingerprint": fp, "feature_schema_fingerprint": preflight["lock"]["feature_schema_fingerprint"], "preprocessing_fingerprint": preflight["preprocessing"]["fingerprint"] if method == "random_forest_reference" else "not_applicable", "dataset_fingerprint": preflight["dataset_sha256"], "development_membership_fingerprint": data_audit["membership"]["membership_fingerprint"], "authorization_fingerprint": auth["authorization_fingerprint"], "fit_attempt_id": f"7g3-{method}-{uuid.uuid4().hex}", "artifact_scope": "research"})
    attempts: list[dict[str, Any]] = []
    fit_rows = []
    baseline_profile_rows = []
    feature_rows: list[dict[str, Any]] = []
    tree_rows: list[dict[str, Any]] = []
    rf_diagnostic_rows = []
    checkpoint_rows = []
    execution = {"step": "7G.3", "authorization_fingerprint": auth["authorization_fingerprint"], "logical_fit_operations": 0, "physical_research_fit_calls": 0, "physical_research_predict_calls": 0, "failed_attempts": 0, "completed_checkpoints": 0, "test_rows_parsed": False, "test_predict_calls": 0, "test_target_accessed": False, "attempts": attempts}
    write_json_atomic(OUT / "final_refit_execution_log.json", execution)
    for method, registry_record in zip(METHODS, records, strict=True):
        if execution["physical_research_fit_calls"] >= auth["max_research_fit_calls"]:
            raise PermissionError("Authorized research fit budget exhausted")
        if method == "global_mean": estimator = GlobalMeanRegressor()
        elif method == "hourly_mean": estimator = HourlyMeanRegressor()
        elif method == "hour_workingday_mean": estimator = HourWorkingdayMeanRegressor()
        else:
            estimator = build_final_random_forest_pipeline({"configuration": preflight["lock"]["estimator_configuration"], "configuration_fingerprint": preflight["lock"]["configuration_fingerprint"]})
        attempt = {"attempt_id": registry_record["fit_attempt_id"], "method_id": method, "operation": "fit", "scope": "research_development_only", "status": "STARTED", "fit_call_number": execution["physical_research_fit_calls"] + 1, "retry_authorized": False, "started_at_local": datetime.now().astimezone().isoformat()}
        attempts.append(attempt)
        execution["logical_fit_operations"] += 1
        execution["physical_research_fit_calls"] += 1
        write_json_atomic(OUT / "final_refit_execution_log.json", execution)
        started = time.perf_counter()
        try:
            estimator.fit(X, y)
            check_is_fitted(estimator)
            fit_seconds = float(time.perf_counter() - started)
            state = _baseline_state(estimator, method) if method != "random_forest_reference" else _rf_diagnostics(estimator, X)[0]
            if method == "random_forest_reference":
                rf_diag, names, trees = _rf_diagnostics(estimator, X)
                rf_diagnostic_rows.append({"method_id": method, **rf_diag, "fit_duration_seconds": fit_seconds})
                feature_rows.extend(names)
                tree_rows.extend(trees)
            else:
                if method == "hourly_mean":
                    for hour in range(24):
                        baseline_profile_rows.append({"method_id": method, "profile_type": "hour", "hr": hour, "workingday": None, "train_count": estimator.hour_count_.get(hour, 0), "mean": estimator.hour_mean_.get(hour), "fallback": hour not in estimator.hour_mean_})
                if method == "hour_workingday_mean":
                    for hour in range(24):
                        for workday in (0, 1):
                            key = (hour, workday)
                            baseline_profile_rows.append({"method_id": method, "profile_type": "hour_workingday", "hr": hour, "workingday": workday, "train_count": estimator.group_count_.get(key, 0), "mean": estimator.group_mean_.get(key), "fallback": key not in estimator.group_mean_})
                baseline_profile_rows.append({"method_id": method, "profile_type": "global", "hr": None, "workingday": None, "train_count": len(y), "mean": float(estimator.global_mean_), "fallback": False})
            metadata = {**registry_record, "fit_runtime_seconds": fit_seconds, "python_version": platform.python_version(), "scikit_learn_version": sklearn.__version__, "numpy_version": np.__version__, "pandas_version": pd.__version__, "joblib_version": joblib.__version__, "random_seed": 42 if method == "random_forest_reference" else None, "fitted_state": state}
            persisted = _persist_research(estimator, method, metadata)
            # Read back only after verifying the physical checksum; no prediction is performed.
            if sha256_file(ROOT / persisted["model_path"]) != persisted["model_sha256"]:
                raise RuntimeError(f"Persisted model checksum mismatch: {method}")
            loaded_meta = read_json(ROOT / persisted["metadata_path"])
            if loaded_meta.get("artifact_scope") != "research" or loaded_meta.get("complete") is not True or loaded_meta.get("authorization_fingerprint") != auth["authorization_fingerprint"]:
                raise RuntimeError(f"Research model metadata mismatch: {method}")
            loaded = joblib.load(ROOT / persisted["model_path"])
            loaded_state = _state_after_load(loaded, method, X)
            if loaded_state != state:
                raise RuntimeError(f"Fitted-state changed after persistence for {method}")
            checkpoint = {"method_id": method, "artifact_scope": "research", "configuration_fingerprint": registry_record["configuration_fingerprint"], "dataset_fingerprint": preflight["dataset_sha256"], "development_membership_fingerprint": data_audit["membership"]["membership_fingerprint"], "feature_schema_fingerprint": registry_record["feature_schema_fingerprint"], "preprocessing_fingerprint": registry_record["preprocessing_fingerprint"], "authorization_fingerprint": auth["authorization_fingerprint"], "attempt_id": registry_record["fit_attempt_id"], "fit_runtime_seconds": fit_seconds, "model_artifact": persisted["model_path"], "model_sha256": persisted["model_sha256"], "payload_digest": canonical_fingerprint({"method_id": method, "state": state, "sha256": persisted["model_sha256"]}), "completion_status": "COMPLETE"}
            checkpoint_path = OUT / "checkpoints" / f"{method}.json"
            if checkpoint_path.exists():
                raise FileExistsError(f"Refusing checkpoint overwrite: {checkpoint_path}")
            write_json_atomic(checkpoint_path, checkpoint)
            execution["completed_checkpoints"] += 1
            attempt["status"] = "COMPLETE"
            attempt["fit_duration_seconds"] = fit_seconds
            attempt["checkpoint"] = str(checkpoint_path.relative_to(ROOT))
            attempt["model_sha256"] = persisted["model_sha256"]
            fit_rows.append({"method_id": method, "n_samples": len(y), "fit_duration_seconds": fit_seconds, "fit_status": "COMPLETE", "physical_fit_call": execution["physical_research_fit_calls"], "configuration_fingerprint": registry_record["configuration_fingerprint"], "state_summary": json.dumps(state, ensure_ascii=False, allow_nan=False, sort_keys=True), **persisted})
            checkpoint_rows.append({"method_id": method, "checkpoint_path": str(checkpoint_path.relative_to(ROOT)), "completion_status": "COMPLETE", "model_sha256": persisted["model_sha256"], "payload_digest": checkpoint["payload_digest"], "fit_attempt_id": registry_record["fit_attempt_id"]})
            write_json_atomic(OUT / "final_refit_execution_log.json", execution)
        except Exception as exc:
            attempt["status"] = "FAILED"
            attempt["error_type"] = type(exc).__name__
            attempt["error"] = str(exc)
            execution["failed_attempts"] += 1
            write_json_atomic(OUT / "final_refit_execution_log.json", execution)
            raise
    _write_csv(OUT / "final_refit_method_registry.csv", records)
    _write_csv(OUT / "final_refit_development_membership_audit.csv", [{**data_audit["membership"], "dataset_fingerprint": preflight["dataset_sha256"], "test_rows_parsed": False}])
    _write_csv(OUT / "final_refit_fit_summary.csv", fit_rows)
    _write_csv(OUT / "final_refit_baseline_profiles.csv", baseline_profile_rows)
    _write_csv(OUT / "final_refit_preprocessing_diagnostics.csv", rf_diagnostic_rows)
    _write_csv(OUT / "final_refit_transformed_feature_names.csv", feature_rows)
    _write_csv(OUT / "final_refit_random_forest_diagnostics.csv", rf_diagnostic_rows)
    _write_csv(OUT / "final_refit_tree_statistics.csv", tree_rows)
    if feature_rows:
        grouped: dict[str, float] = {}
        for row in feature_rows:
            group = str(row["source_feature"])
            grouped[group] = grouped.get(group, 0.0) + row["importance"]
        _write_csv(OUT / "final_refit_feature_importance.csv", [{"source_feature_group": k, "importance_sum": v, "scope": "development_refit_impurity_based"} for k, v in sorted(grouped.items())])
    _write_csv(OUT / "final_refit_checkpoint_inventory.csv", checkpoint_rows)
    _write_csv(OUT / "final_refit_execution_attempts.csv", attempts)
    _write_csv(OUT / "final_refit_data_access_audit.csv", [{"event": "dataset_sha256", "scope": "full file bytes only", "test_rows_parsed": False, "test_target_accessed": False, "detail": data_audit["dataset_fingerprint_verified_before_parse"]}, {"event": "development_parse", "scope": "first 13915 Development rows and approved columns", "test_rows_parsed": False, "test_target_accessed": False, "detail": json.dumps(data_audit, ensure_ascii=False, allow_nan=False, sort_keys=True)}])
    checks = [
        ("preflight", "PASS", "configuration, protocol inputs, provenance and data fingerprint checked before parse"),
        ("development_membership", "PASS", json.dumps(data_audit["membership"], allow_nan=False, sort_keys=True)),
        ("fit_budget", "PASS" if execution["physical_research_fit_calls"] == 4 else "FAIL", str(execution["physical_research_fit_calls"])),
        ("research_predict_forbidden", "PASS" if execution["physical_research_predict_calls"] == 0 else "FAIL", str(execution["physical_research_predict_calls"])),
        ("test_isolation", "PASS" if not data_audit["test_rows_parsed"] and not data_audit["test_target_accessed"] else "FAIL", "Development-only usecols+nrows parse"),
        ("four_checkpoints", "PASS" if execution["completed_checkpoints"] == 4 else "FAIL", str(execution["completed_checkpoints"])),
        ("academic_acceptance", "PENDING", "Technical refit only; group academic review remains required"),
        ("gb_stale_tmp_provenance", "PENDING", "Preserved non-blocking historical provenance issue"),
    ]
    _write_csv(OUT / "final_refit_integrity_checks.csv", [{"check_id": k, "status": s, "blocking": s == "FAIL", "evidence": e} for k, s, e in checks])
    execution.update({"logical_fit_operations": 4, "physical_research_fit_calls": 4, "physical_research_predict_calls": 0, "failed_attempts": 0, "completed_checkpoints": 4, "dataset_fingerprint": preflight["dataset_sha256"], "development_membership_fingerprint": data_audit["membership"]["membership_fingerprint"], "data_access_audit": data_audit, "completion_status": "COMPLETE", "duration_measured_per_method": True})
    write_json_atomic(OUT / "final_refit_execution_log.json", execution)
    return {"preflight": preflight, "protocol": protocol, "authorization": auth, "data_access_audit": data_audit, "fit_rows": fit_rows, "checkpoint_rows": checkpoint_rows, "checks": checks, "execution": execution}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="metadata-only preflight; does not parse research data")
    parser.add_argument("--run-refit", action="store_true", help="use the saved explicit 7G.3 authorization; exactly four Development-only fits, no predict")
    parser.add_argument("--resume", action="store_true", help="verify-only resume; never refit")
    parser.add_argument("--verify-refit", action="store_true", help="verify persisted checkpoints only; no fit/predict")
    parser.add_argument("--confirm-protocol-and-authorize", action="store_true", help="record the explicit protocol confirmation and one-use authorization in the current request")
    args = parser.parse_args()
    if sum((args.preflight, args.run_refit, args.resume, args.verify_refit, args.confirm_protocol_and_authorize)) > 1:
        raise SystemExit("Choose one operation")
    if args.run_refit:
        result = run_refit()
        artifacts = finalize_artifacts(result)
        print(json.dumps({"status": "COMPLETE", "fit_calls": result["execution"]["physical_research_fit_calls"], "predict_calls": result["execution"]["physical_research_predict_calls"], "checkpoints": result["execution"]["completed_checkpoints"], "manifest_rows": artifacts["manifest_rows"]}, ensure_ascii=False))
    elif args.preflight:
        result = _load_preflight()
        print(json.dumps({"status": result["preflight_status"], "selected": result["lock"]["selected_method_id"], "configuration_fingerprint": result["lock"]["configuration_fingerprint"], "dataset_fingerprint": result["dataset_sha256"], "research_data_parsed": False}, ensure_ascii=False))
    elif args.confirm_protocol_and_authorize:
        result = record_group_confirmation()
        print(json.dumps({"protocol_confirmed": result["protocol"]["protocol_confirmed"], "authorization_fingerprint": result["authorization"]["authorization_fingerprint"], "fit_budget": result["authorization"]["max_research_fit_calls"], "predict_budget": result["authorization"]["max_research_predict_calls"]}, ensure_ascii=False))
    elif args.resume or args.verify_refit:
        verification = verify_completed_checkpoints()
        print(json.dumps({"status": verification["status"], "checkpoint_count": verification["checkpoint_count"], "new_fit_calls": 0, "new_predict_calls": 0}, ensure_ascii=False))
    else:
        print("7G.3 research refit runner ready; no data loaded and no fit/predict performed. Use --preflight or the explicitly authorized --run-refit.")


if __name__ == "__main__":
    main()
