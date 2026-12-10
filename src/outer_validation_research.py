"""Authorized, scoped outer-validation execution for exactly eight locked methods.

This module is deliberately separate from the 7F.2 synthetic-only runner. It
loads only the first 13,915 ordered train/validation records from the processed
CSV and never parses the outer-test target. Execution requires the current
step-scoped authorization record and cannot select or refit a final model.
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.cv_artifact_serialization import (
    build_checkpoint_payload,
    build_prediction_records,
    canonical_sha256,
    read_checkpoint,
    validate_prediction_records,
    write_checkpoint_atomic,
)
from src.cv_feature_engineering import CV_RAW_FEATURES, validate_cv_raw_features
from src.metrics import calculate_mae_improvement, calculate_regression_metrics
from src.outer_validation_evaluation import (
    REQUIRED_METHODS,
    ROOT,
    _compare_estimator_configuration,
    _fresh_factory_map,
    _read_registry,
    _strict_json,
    _strict_write,
    validate_evaluation_inputs,
    validate_research_authorization,
    verify_factories,
    verify_outer_split_metadata,
    verify_research_handoff,
)


OUTPUT_DIR = ROOT / "outputs/model_selection/outer_validation"
DATA_PATH = ROOT / "data/processed/hour_cleaned.csv"
PREPARATION_DIR = ROOT / "outputs/model_selection/preparation"
PIPELINE_DIR = ROOT / "outputs/model_selection/pipeline_preparation"
SCHEMA_PATH = ROOT / "outputs/cross_validation/cv_feature_schema_confirmed.json"
CONTRACT_PATH = ROOT / "outputs/cross_validation/temporal_cv_contract_confirmed.json"
SPLIT_PATH = ROOT / "outputs/eda/eda_scope.json"
EXPECTED_DATASET_SHA256 = "e9214426e557b2696f76a13d94da75d1e30284c0a52a364b68e1dc96b1b835c1"
TRAIN_ROWS = 10437
VALIDATION_ROWS = 3478
SCOPED_ROWS = TRAIN_ROWS + VALIDATION_ROWS
TRAIN_START = "2011-01-01 00:00:00"
TRAIN_END = "2012-03-15 23:00:00"
VALIDATION_START = "2012-03-16 00:00:00"
VALIDATION_END = "2012-08-07 23:00:00"
TEST_START = "2012-08-08 00:00:00"
RESEARCH_FOLD_ID = "outer_validation_7f3"
USER_AUTH_SOURCE = "Current user request: BƯỚC 7F.3, section 3; authorization is limited to this step's eight method evaluations."
SUPPLEMENT_AUTH_SOURCE = "Current user request: BƯỚC 7F.3.1 — RETRY AUTHORIZATION AND RESUME OUTER VALIDATION, section 2; exactly one additional Linear Regression fit and predict, aggregate cap nine calls each."
AUTHORIZATION_SUPPLEMENT_PATH = OUTPUT_DIR / "outer_validation_execution_authorization_supplement_7f3_1.json"
LOGICAL_EVALUATION_BUDGET = 8
RESEARCH_CALL_BUDGET = 9
TARGET_COLUMN = "cnt"
METRIC_POLICY = {
    "primary": "clipped MAE, lower is better",
    "secondary": "clipped RMSE, lower is better",
    "tertiary": "clipped R2, higher is better; undefined is null with reason",
    "raw_predictions_retained": True,
    "clipping": "maximum(raw_prediction, 0)",
    "round_before_metric": False,
    "rtol": 1e-10,
    "atol": 1e-10,
    "undefined_r2": "null plus reason",
}
CONFIRMED_SELECTION_POLICY = {
    "status": "confirmed_for_step_7f3_only",
    "source": USER_AUTH_SOURCE,
    "candidate_methods": list(REQUIRED_METHODS),
    "all_eight_eligible_for_step_7f4_consideration": True,
    "baselines_may_be_considered_as_final_alternatives": True,
    "primary_metric": "clipped MAE ascending",
    "secondary_metric": "clipped RMSE ascending",
    "tertiary_metric": "clipped R2 descending when defined",
    "numeric_tolerance": {"rtol": 1e-10, "atol": 1e-10, "meaning": "floating point tie detection only"},
    "remaining_tie": "group_review_required",
    "no_tie_break_by_cv_sd_or_method_id": True,
    "cv_sd_runtime_complexity_interpretability": "supplementary evidence only",
    "weighted_composite_score": False,
    "practical_equivalence_margin": False,
    "clipping": "maximum(raw_prediction, 0)",
    "round_before_metric": False,
    "random_state": 42,
    "success_criterion": "at least 20% MAE reduction versus Hourly Mean fitted on outer-train",
    "no_tuning_on_outer_validation": True,
    "outer_test_access": False,
    "final_model_selection_in_7f3": False,
    "academic_acceptance": False,
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    except Exception:
        try:
            os.unlink(name)
        except FileNotFoundError:
            pass
        raise


def _write_csv(path: Path, rows: list[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to create empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    except Exception:
        try:
            os.unlink(name)
        except FileNotFoundError:
            pass
        raise


def _atomic_write_probe(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    fd, first = tempfile.mkstemp(prefix=".7f3_write_probe_", suffix=".tmp", dir=directory)
    second = first + ".moved"
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(b"outer-validation-atomic-write-probe")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(first, second)
        if Path(second).read_bytes() != b"outer-validation-atomic-write-probe":
            raise OSError("Atomic write probe content mismatch")
    finally:
        Path(first).unlink(missing_ok=True)
        Path(second).unlink(missing_ok=True)


def _fingerprint_split(regions: Mapping[str, Mapping[str, Any]]) -> str:
    payload = {name: {key: regions[name][key] for key in ("start", "end", "row_count")}
               for name in ("train", "validation", "test")}
    return canonical_sha256(payload)


def _configuration_payload(registry: list[Mapping[str, Any]]) -> dict[str, Any]:
    return {str(row["method_id"]): {
        "configuration_fingerprint": str(row["configuration_fingerprint"]),
        "configuration_source": str(row["configuration_source"]),
        "hyperparameters": json.loads(str(row["hyperparameters_json"])),
    } for row in registry}


def _source_provenance() -> dict[str, Any]:
    modules = [
        "src/outer_validation_research.py", "src/outer_validation_evaluation.py",
        "src/baselines.py", "src/cv_feature_engineering.py", "src/cv_preprocessing_pipeline.py",
        "src/linear_regression_cv.py", "src/random_forest_cv.py", "src/gradient_boosting_cv.py",
        "src/metrics.py", "src/cv_artifact_serialization.py",
    ]
    return {name: _sha256_file(ROOT / name) for name in modules if (ROOT / name).is_file()}


def _check_supporting_acceptance() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    rf_report_path = ROOT / "outputs/cross_validation/random_forest/acceptance/random_forest_cv_final_report.json"
    rf_handoff_path = ROOT / "outputs/cross_validation/random_forest/acceptance/step7e_handoff.json"
    gb_report_path = ROOT / "outputs/cross_validation/gradient_boosting/acceptance/gradient_boosting_cv_final_report.json"
    gb_handoff_path = ROOT / "outputs/cross_validation/gradient_boosting/acceptance/step7f_handoff.json"
    rf_report, rf_handoff = _strict_json(rf_report_path), _strict_json(rf_handoff_path)
    gb_report, gb_handoff = _strict_json(gb_report_path), _strict_json(gb_handoff_path)
    rf_ok = rf_report.get("technical_acceptance") is True and rf_handoff.get("technical_acceptance") is True
    checks.append({"check_id": "random_forest_technical_acceptance", "status": "PASS" if rf_ok else "FAIL",
                   "evidence": str(rf_report_path.relative_to(ROOT))})
    rf_alignment = rf_report.get("timestamp_alignment", {})
    recovery = _strict_json(ROOT / "outputs/cross_validation/random_forest/acceptance/random_forest_cv_timestamp_recovery_report.json")
    recovered_oof = ROOT / "outputs/cross_validation/random_forest/acceptance/random_forest_cv_rf_cv_017_oof_recovered.csv"
    recovered_meta = recovery.get("recovered_metadata", {})
    recovered_artifact = recovery.get("recovered_oof_artifact", {})
    rf_alignment_ok = (rf_alignment.get("recovered_metadata", {}).get("timestamp_unique_per_candidate") is True
                       and rf_alignment.get("recovered_metadata", {}).get("actual_matches_reference_baseline_linear") is True
                       and recovery.get("max_metric_absolute_error", {}).get("pooled_mae") == 0.0
                       and recovered_meta.get("timestamp_unique_per_candidate") is True
                       and recovered_meta.get("actual_matches_reference_baseline_linear") is True
                       and recovered_artifact.get("rows") == 5251 and recovered_oof.is_file()
                       and _sha256_file(recovered_oof) == recovered_artifact.get("sha256"))
    checks.append({"check_id": "random_forest_recovered_oof_provenance", "status": "PASS" if rf_alignment_ok else "FAIL",
                   "evidence": "7D.5 recovered OOF and timestamp recovery report"})
    gb_ok = gb_report.get("technical_acceptance") is True and gb_handoff.get("gradient_boosting_cv_technical_acceptance") is True
    checks.append({"check_id": "gradient_boosting_corrected_acceptance", "status": "PASS" if gb_ok else "FAIL",
                   "evidence": str(gb_report_path.relative_to(ROOT))})
    corrections = ROOT / "outputs/cross_validation/gradient_boosting/corrections/7e5_1/gradient_boosting_cv_reacceptance_report.json"
    correction_exists = corrections.is_file()
    if correction_exists:
        correction = _strict_json(corrections)
        correction_ok = correction.get("technical_acceptance") is True
    else:
        correction_ok = bool(gb_report.get("correction_history"))
    checks.append({"check_id": "gradient_boosting_7e5_1_correction_provenance", "status": "PASS" if correction_ok else "FAIL",
                   "evidence": str(corrections.relative_to(ROOT)) if correction_exists else "canonical final report correction_history"})
    return checks, {"random_forest": {"technical_acceptance": rf_ok, "timestamp_alignment": rf_alignment_ok,
                                      "handoff_preserved": rf_handoff},
                    "gradient_boosting": {"technical_acceptance": gb_ok, "correction_provenance": correction_ok,
                                          "handoff_preserved": gb_handoff}}


def _registry_and_sources() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    handoff = _strict_json(PIPELINE_DIR / "step7f3_handoff.json")
    if handoff.get("outer_validation_pipeline_preparation_complete") is not True or handoff.get("ready_for_outer_validation_authorization_review") is not True:
        raise PermissionError("7F.2 pipeline preparation handoff is not ready for authorization review")
    # The 7F.2 historical lock must remain unchanged; this prompt's scoped authorization is recorded separately.
    if any(handoff.get(field) is not False for field in ("research_execution_authorized", "ready_for_outer_validation_execution",
                                                          "final_model_selected", "test_evaluated", "academic_acceptance")):
        raise PermissionError("Historical 7F.2 handoff lock or academic status was altered")
    verify_research_handoff()
    registry = _read_registry()
    if [row["method_id"] for row in registry] != list(REQUIRED_METHODS):
        raise ValueError("Registry method order/identities differ from the locked eight-method order")
    for row in registry:
        if row.get("eligibility_approved", "").lower() != "false":
            raise ValueError("7F.1 candidate eligibility artifact must remain historical and unchanged")
    factories_check = verify_factories(registry)
    config_report = _strict_json(PREPARATION_DIR / "final_model_selection_preparation_report.json")
    if config_report.get("dataset_fingerprint") != EXPECTED_DATASET_SHA256:
        raise ValueError("7F.1 preparation dataset fingerprint mismatch")
    config_csv = PREPARATION_DIR / "final_model_configuration_verification.csv"
    with config_csv.open(encoding="utf-8-sig", newline="") as stream:
        config_rows = list(csv.DictReader(stream))
    accepted_config_statuses = {
        "PASS",
        # 7F.1 explicitly records the tuned RF fingerprint as source-read
        # because it is recovered from the accepted ranking/OOF artifacts.
        "PASS_SOURCE_CONFIG_READ",
    }
    if len(config_rows) != 8 or any(row.get("status") not in accepted_config_statuses for row in config_rows):
        raise ValueError("7F.1 configuration verification is incomplete or contains a non-PASS")
    for row in config_rows:
        registry_row = next(item for item in registry if item["method_id"] == row["method_id"])
        if row.get("fingerprint") != registry_row["configuration_fingerprint"] or row.get("fingerprint_matches_source", "").lower() != "true":
            raise ValueError(f"Configuration fingerprint source mismatch for {row['method_id']}")
    policy_proposal = _strict_json(PREPARATION_DIR / "final_model_selection_policy_proposal.json")
    if policy_proposal.get("student_approval") is not False:
        raise ValueError("Expected the historical policy artifact to remain an unapproved proposal")
    schema = _strict_json(SCHEMA_PATH)
    if len(schema.get("raw_input_features", [])) != 11 or len(schema.get("candidate_features", [])) != 18:
        raise ValueError("Confirmed CV feature schema does not match 11 raw and 18 candidate features")
    if schema.get("feature_selection_completed") is not False or schema.get("academic_acceptance") is not False:
        raise ValueError("Confirmed schema feature-selection/academic flags are inconsistent")
    contract = _strict_json(CONTRACT_PATH)
    if contract.get("dataset_fingerprint_sha256") != EXPECTED_DATASET_SHA256:
        raise ValueError("Confirmed temporal CV contract fingerprint mismatch")
    regions = _strict_json(SPLIT_PATH)["boundaries"]["regions"]
    verify_outer_split_metadata(regions)
    plan = _strict_json(PREPARATION_DIR / "outer_validation_evaluation_plan.json")
    if (plan.get("methods") != list(REQUIRED_METHODS) or plan.get("expected_fit_operations", {}).get("total") != 8
            or plan.get("expected_validation_predict_calls") != 8 or plan.get("fit_only_on_outer_train") is not True
            or plan.get("preprocessing_fit_only_on_outer_train") is not True
            or plan.get("tune_or_early_stop_on_outer_validation") is not False
            or plan.get("outer_test", {}).get("target_access") != "prohibited before 7G"):
        raise ValueError("Locked 7F.1 evaluation plan conflicts with the 7F.3 authorization")
    checks, supporting = _check_supporting_acceptance()
    if any(row["status"] != "PASS" for row in checks):
        raise ValueError("A source-model acceptance or correction-provenance check failed")
    baseline_targets = PREPARATION_DIR / "final_model_cv_comparison.csv"
    with baseline_targets.open(encoding="utf-8-sig", newline="") as stream:
        comparison_rows = list(csv.DictReader(stream))
    if {row["method_id"] for row in comparison_rows} != set(REQUIRED_METHODS):
        raise ValueError("CV comparison lacks one or more locked methods")
    return registry, {"factories": factories_check, "source_acceptance_checks": checks,
                      "source_acceptance": supporting, "cv_comparison_rows": comparison_rows,
                      "schema": schema, "contract": contract, "regions": regions, "evaluation_plan": plan,
                      "registry_sha256": _sha256_file(PREPARATION_DIR / "final_model_candidate_registry.csv"),
                      "schema_fingerprint": canonical_sha256(schema["candidate_features"]),
                      "split_fingerprint": _fingerprint_split(regions),
                      "policy_proposal": policy_proposal}, handoff


def _dataset_fingerprint_check() -> tuple[str, bool]:
    observed = _sha256_file(DATA_PATH)
    return observed, observed == EXPECTED_DATASET_SHA256


def _write_authorization_artifacts(registry: list[Mapping[str, Any]], verified: Mapping[str, Any], dataset_sha: str) -> dict[str, Any]:
    policy = dict(CONFIRMED_SELECTION_POLICY)
    policy_fp = canonical_sha256(policy)
    eligibility = {
        "status": "confirmed_for_step_7f3_only", "source": USER_AUTH_SOURCE,
        "eligible_method_ids": list(REQUIRED_METHODS), "eligible_method_count": 8,
        "all_eight_may_be_considered_in_7f4": True, "baselines_may_be_final_alternatives": True,
        "candidate_registry_sha256": verified["registry_sha256"], "selection_in_7f3": False,
        "final_model_selected": False, "academic_acceptance": False,
    }
    eligibility_fp = canonical_sha256(eligibility)
    code_provenance = _source_provenance()
    execution_config = {
        "scope": "Bước 7F.3 only", "method_ids": list(REQUIRED_METHODS), "logical_evaluation_budget": 8,
        "research_fit_call_budget": 8, "research_predict_call_budget": 8,
        "expected_train_rows": TRAIN_ROWS, "expected_validation_rows": VALIDATION_ROWS,
        "scoped_loader": "pandas.read_csv(data/processed/hour_cleaned.csv, nrows=13915, usecols=allowlist); no test rows parsed",
        "outer_train_boundary": {"start": TRAIN_START, "end": TRAIN_END},
        "outer_validation_boundary": {"start": VALIDATION_START, "end": VALIDATION_END},
        "outer_test_boundary_metadata_only": {"start": TEST_START, "rows": 3464},
        "outer_test_target_access": False, "fit_scope": "outer-train only", "prediction_scope": "outer validation only",
        "fresh_factory_per_method": True, "preprocessing_fit_on_outer_train_only": True,
        "resume_requires_all_fingerprints": True, "resume_reuse_does_not_fit_or_predict": True,
        "test_evaluated": False, "final_model_selected": False, "final_model_refitted": False,
        "training_configuration_fingerprints": {str(row["method_id"]): str(row["configuration_fingerprint"]) for row in registry},
        "dataset_fingerprint": dataset_sha, "candidate_registry_fingerprint": verified["registry_sha256"],
        "split_fingerprint": verified["split_fingerprint"], "feature_schema_fingerprint": verified["schema_fingerprint"],
        "metric_policy_fingerprint": canonical_sha256(METRIC_POLICY), "selection_policy_fingerprint": policy_fp,
        "eligibility_fingerprint": eligibility_fp, "source_code_sha256": code_provenance,
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__, "platform": platform.platform()},
        "academic_acceptance": False,
    }
    execution_config_fp = canonical_sha256(execution_config)
    authorization = {
        "status": "authorized_for_step_7f3_only", "authorized": True, "scope": "exactly eight outer-train fit and outer-validation predict evaluations",
        "source": USER_AUTH_SOURCE, "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_registry_fingerprint": verified["registry_sha256"], "dataset_fingerprint": dataset_sha,
        "split_fingerprint": verified["split_fingerprint"], "feature_schema_fingerprint": verified["schema_fingerprint"],
        "metric_policy_fingerprint": canonical_sha256(METRIC_POLICY), "selection_policy_fingerprint": policy_fp,
        "eligibility_fingerprint": eligibility_fp, "execution_configuration_fingerprint": execution_config_fp,
        "logical_evaluation_budget": 8, "fit_call_budget": 8, "predict_call_budget": 8,
        "outer_test_target_access": False, "final_model_selection": False, "refit": False,
        "test_evaluated": False, "academic_acceptance": False,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _atomic_write_probe(OUTPUT_DIR)
    policy_path = OUTPUT_DIR / "final_model_selection_policy_confirmed.json"
    eligibility_path = OUTPUT_DIR / "outer_validation_candidate_eligibility_confirmed.json"
    execution_path = OUTPUT_DIR / "outer_validation_execution_configuration.json"
    authorization_path = OUTPUT_DIR / "outer_validation_execution_authorization.json"
    paths = (policy_path, eligibility_path, execution_path, authorization_path)
    present = tuple(path.is_file() for path in paths)
    if any(present):
        if not all(present):
            raise ValueError("Existing 7F.3 authorization bundle is incomplete; refusing to overwrite history")
        # Resume keeps the exact initial records and their fingerprint. The new
        # retry authorization is separately recorded and validated below.
        saved_policy = _strict_json(policy_path)
        saved_eligibility = _strict_json(eligibility_path)
        saved_execution = _strict_json(execution_path)
        saved_authorization = _strict_json(authorization_path)
        saved_config = {key: value for key, value in saved_execution.items() if key != "fingerprint"}
        if (saved_policy.get("fingerprint") != canonical_sha256({key: value for key, value in saved_policy.items() if key != "fingerprint"})
                or saved_eligibility.get("fingerprint") != canonical_sha256({key: value for key, value in saved_eligibility.items() if key != "fingerprint"})
                or saved_execution.get("fingerprint") != canonical_sha256(saved_config)
                or saved_authorization.get("execution_configuration_fingerprint") != saved_execution.get("fingerprint")
                or saved_authorization.get("candidate_registry_fingerprint") != verified["registry_sha256"]
                or saved_authorization.get("dataset_fingerprint") != dataset_sha
                or saved_authorization.get("split_fingerprint") != verified["split_fingerprint"]
                or saved_authorization.get("feature_schema_fingerprint") != verified["schema_fingerprint"]
                or saved_authorization.get("selection_policy_fingerprint") != policy_fp
                or saved_eligibility.get("fingerprint") != eligibility_fp):
            raise ValueError("Existing 7F.3 authorization bundle does not bind to verified research inputs")
        return {"authorization": saved_authorization, "execution_configuration": saved_config,
                "policy": {key: value for key, value in saved_policy.items() if key != "fingerprint"},
                "eligibility": {key: value for key, value in saved_eligibility.items() if key != "fingerprint"},
                "execution_configuration_fingerprint": str(saved_execution["fingerprint"])}
    # First-run creation only; never overwrite authorization or policy history.
    _strict_write(policy_path, {**policy, "fingerprint": policy_fp})
    _strict_write(eligibility_path, {**eligibility, "fingerprint": eligibility_fp})
    _strict_write(execution_path, {**execution_config, "fingerprint": execution_config_fp})
    _strict_write(authorization_path, authorization)
    return {"authorization": authorization, "execution_configuration": execution_config,
            "policy": policy, "eligibility": eligibility, "execution_configuration_fingerprint": execution_config_fp}


def _authorization_flags(authorization: Mapping[str, Any], verified: Mapping[str, Any], dataset_sha: str) -> dict[str, bool]:
    return {
        "input_handoff_valid": True,
        "pipeline_handoff_valid": True,
        "selection_policy_approved": authorization.get("selection_policy_fingerprint") == canonical_sha256(CONFIRMED_SELECTION_POLICY),
        "candidate_eligibility_approved": authorization.get("eligibility_fingerprint") == canonical_sha256({
            "status": "confirmed_for_step_7f3_only", "source": USER_AUTH_SOURCE,
            "eligible_method_ids": list(REQUIRED_METHODS), "eligible_method_count": 8,
            "all_eight_may_be_considered_in_7f4": True, "baselines_may_be_final_alternatives": True,
            "candidate_registry_sha256": verified["registry_sha256"], "selection_in_7f3": False,
            "final_model_selected": False, "academic_acceptance": False,
        }),
        "evaluation_plan_confirmed": authorization.get("scope") == "exactly eight outer-train fit and outer-validation predict evaluations",
        "configuration_fingerprints_valid": authorization.get("candidate_registry_fingerprint") == verified["registry_sha256"],
        "protected_split_valid": authorization.get("split_fingerprint") == verified["split_fingerprint"],
        "explicit_research_execution_authorized": authorization.get("authorized") is True and authorization.get("dataset_fingerprint") == dataset_sha,
    }


def _validate_authorization_artifacts(verified: Mapping[str, Any], dataset_sha: str) -> dict[str, Any]:
    authorization = _strict_json(OUTPUT_DIR / "outer_validation_execution_authorization.json")
    execution = _strict_json(OUTPUT_DIR / "outer_validation_execution_configuration.json")
    policy = _strict_json(OUTPUT_DIR / "final_model_selection_policy_confirmed.json")
    eligibility = _strict_json(OUTPUT_DIR / "outer_validation_candidate_eligibility_confirmed.json")
    if authorization.get("status") != "authorized_for_step_7f3_only" or authorization.get("scope") != "exactly eight outer-train fit and outer-validation predict evaluations":
        raise PermissionError("No current step-scoped outer-validation authorization")
    if authorization.get("outer_test_target_access") is not False or authorization.get("final_model_selection") is not False or authorization.get("refit") is not False:
        raise PermissionError("Authorization exceeds the current 7F.3 scope")
    supplement = _strict_json(AUTHORIZATION_SUPPLEMENT_PATH)
    log = _strict_json(OUTPUT_DIR / "outer_validation_execution_log.json")
    old_auth_sha = _sha256_file(OUTPUT_DIR / "outer_validation_execution_authorization.json")
    prior_fit = sum(int(event.get("fit_calls", 0)) for event in log.get("events", []))
    prior_predict = sum(int(event.get("predict_calls", 0)) for event in log.get("events", []))
    failed_lr = [event for event in log.get("events", []) if event.get("method_id") == "linear_regression_cv" and event.get("status") == "failed"]
    if (supplement.get("status") != "authorized_supplement_for_step_7f3_1"
            or supplement.get("authorized") is not True
            or supplement.get("source") != SUPPLEMENT_AUTH_SOURCE
            or supplement.get("original_authorization_sha256") != old_auth_sha
            or supplement.get("original_execution_configuration_fingerprint") != authorization.get("execution_configuration_fingerprint")
            or supplement.get("candidate_registry_fingerprint") != verified["registry_sha256"]
            or supplement.get("dataset_fingerprint") != dataset_sha
            or supplement.get("split_fingerprint") != verified["split_fingerprint"]
            or supplement.get("feature_schema_fingerprint") != verified["schema_fingerprint"]
            or supplement.get("retry_method_id") != "linear_regression_cv"
            or supplement.get("additional_fit_call_budget") != 1
            or supplement.get("additional_predict_call_budget") != 1
            or supplement.get("cumulative_fit_call_budget") != RESEARCH_CALL_BUDGET
            or supplement.get("cumulative_predict_call_budget") != RESEARCH_CALL_BUDGET
            or supplement.get("logical_evaluation_budget") != LOGICAL_EVALUATION_BUDGET
            or supplement.get("prior_fit_calls") != 4
            or supplement.get("prior_predict_calls") != 4
            or supplement.get("prior_completed_checkpoints") != 3
            or supplement.get("prior_failed_retry_events") != 1
            or prior_fit > RESEARCH_CALL_BUDGET or prior_predict > RESEARCH_CALL_BUDGET
            or len(failed_lr) != 1
            or int(log.get("completed_logical_evaluations", 0)) > LOGICAL_EVALUATION_BUDGET):
        raise PermissionError("7F.3.1 supplemental authorization does not match the recorded failed Linear Regression attempt")
    if execution.get("fingerprint") != canonical_sha256({k: v for k, v in execution.items() if k != "fingerprint"}):
        raise ValueError("Execution configuration fingerprint mismatch")
    if authorization.get("execution_configuration_fingerprint") != execution.get("fingerprint"):
        raise ValueError("Authorization/execution configuration binding mismatch")
    if policy.get("fingerprint") != canonical_sha256({k: v for k, v in policy.items() if k != "fingerprint"}):
        raise ValueError("Confirmed policy fingerprint mismatch")
    if eligibility.get("fingerprint") != canonical_sha256({k: v for k, v in eligibility.items() if k != "fingerprint"}):
        raise ValueError("Candidate eligibility fingerprint mismatch")
    if eligibility.get("eligible_method_ids") != list(REQUIRED_METHODS) or eligibility.get("eligible_method_count") != 8:
        raise ValueError("Confirmed candidate eligibility is not the exact eight-method set")
    flags = _authorization_flags(authorization, verified, dataset_sha)
    validate_research_authorization(flags)
    return {"authorization": authorization, "execution_configuration": execution,
            "policy": policy, "eligibility": eligibility, "supplement": supplement, "guard_flags": flags}


def _load_scoped_dataset(dataset_sha: str) -> dict[str, Any]:
    """Read only the ordered 10,437 train + 3,478 validation CSV records."""
    if dataset_sha != EXPECTED_DATASET_SHA256:
        raise ValueError("Dataset fingerprint does not match the confirmed contract")
    usecols = ["instant", "timestamp", *CV_RAW_FEATURES, TARGET_COLUMN]
    header = pd.read_csv(DATA_PATH, nrows=0)
    if not set(usecols).issubset(header.columns):
        raise ValueError(f"Processed dataset lacks scoped columns: {sorted(set(usecols)-set(header.columns))}")
    scoped = pd.read_csv(DATA_PATH, nrows=SCOPED_ROWS, usecols=usecols)
    if len(scoped) != SCOPED_ROWS:
        raise ValueError(f"Scoped loader returned {len(scoped)} rows; expected {SCOPED_ROWS}")
    scoped["timestamp"] = pd.to_datetime(scoped["timestamp"], errors="raise")
    if scoped["timestamp"].isna().any() or scoped["timestamp"].duplicated().any() or not scoped["timestamp"].is_monotonic_increasing:
        raise ValueError("Scoped timestamps must be valid, unique and strictly ordered")
    if not pd.api.types.is_integer_dtype(scoped["instant"]) or scoped["instant"].duplicated().any():
        raise ValueError("Dataset row identifier instant must be unique integer metadata")
    train_mask = scoped["timestamp"].between(pd.Timestamp(TRAIN_START), pd.Timestamp(TRAIN_END), inclusive="both")
    validation_mask = scoped["timestamp"].between(pd.Timestamp(VALIDATION_START), pd.Timestamp(VALIDATION_END), inclusive="both")
    if int(train_mask.sum()) != TRAIN_ROWS or int(validation_mask.sum()) != VALIDATION_ROWS or not (train_mask | validation_mask).all():
        raise ValueError("Scoped rows do not match the locked train/validation boundaries and counts")
    if scoped["timestamp"].max() != pd.Timestamp(VALIDATION_END) or scoped["timestamp"].min() != pd.Timestamp(TRAIN_START):
        raise ValueError("Scoped loader boundary timestamps differ from the confirmed split")
    if (scoped["timestamp"] >= pd.Timestamp(TEST_START)).any():
        raise ValueError("Scoped loader unexpectedly materialized a timestamp at or beyond outer test")
    train_rows = scoped.loc[train_mask].copy()
    validation_rows = scoped.loc[validation_mask].copy()
    train_x = train_rows.loc[:, list(CV_RAW_FEATURES)].copy()
    validation_x = validation_rows.loc[:, list(CV_RAW_FEATURES)].copy()
    train_y = train_rows[TARGET_COLUMN].astype(float).rename("cnt")
    validation_y = validation_rows[TARGET_COLUMN].astype(float).rename("cnt")
    train_meta = pd.DataFrame({"row_identifier": train_rows["instant"].astype(int), "timestamp": train_rows["timestamp"]}, index=train_rows.index)
    validation_meta = pd.DataFrame({"row_identifier": validation_rows["instant"].astype(int), "timestamp": validation_rows["timestamp"]}, index=validation_rows.index)
    if train_meta["row_identifier"].isin(validation_meta["row_identifier"]).any():
        raise ValueError("Outer train and validation row identities overlap")
    if not train_x.index.equals(train_y.index) or not validation_x.index.equals(validation_y.index):
        raise ValueError("Scoped X/y indices are misaligned")
    validate_cv_raw_features(train_x)
    validate_cv_raw_features(validation_x)
    if not np.isfinite(train_y.to_numpy()).all() or (train_y < 0).any() or not np.isfinite(validation_y.to_numpy()).all() or (validation_y < 0).any():
        raise ValueError("Scoped targets must be finite and nonnegative")
    return {"train_X": train_x, "train_y": train_y, "train_metadata": train_meta,
            "validation_X": validation_x, "validation_y": validation_y, "validation_metadata": validation_meta,
            "scoped_row_count": int(len(scoped)), "outer_test_target_rows_parsed": 0,
            "source_csv_sha256": dataset_sha}


def guarded_scoped_load(authorization_flags: Mapping[str, Any], dataset_sha: str) -> dict[str, Any]:
    """Authorization is rechecked immediately before the only CSV data loader."""
    validate_research_authorization(authorization_flags)
    if dataset_sha != EXPECTED_DATASET_SHA256:
        raise PermissionError("Dataset fingerprint not bound to the confirmed research contract")
    return _load_scoped_dataset(dataset_sha)


def _state_fingerprint(model: Any) -> str:
    if not isinstance(model, Pipeline):
        learned = {key: value for key, value in model.__dict__.items()
                   if key.endswith("_") and key != "feature_names_in_"}
        normalized = {key: ({str(k): v for k, v in value.items()} if isinstance(value, dict) else value)
                      for key, value in learned.items()}
        return canonical_sha256({"baseline_state": model.get_params(deep=False), "learned_state": normalized})
    preprocessing = model.named_steps["preprocessing"]
    feature_engineer = preprocessing.named_steps["feature_engineering"]
    transformer = preprocessing.named_steps["preprocessor"]
    state: dict[str, Any] = {"feature_names_out": list(feature_engineer.get_feature_names_out())}
    categorical = transformer.named_transformers_["categorical"]
    state["categories"] = [[str(value) for value in group] for group in categorical.categories_]
    numerical = transformer.named_transformers_.get("numerical")
    if hasattr(numerical, "mean_"):
        state["scaler_mean"] = np.asarray(numerical.mean_, dtype=float).tolist()
        state["scaler_scale"] = np.asarray(numerical.scale_, dtype=float).tolist()
    return canonical_sha256(state)


def _finite_matrix(matrix: Any) -> bool:
    values = matrix.data if hasattr(matrix, "tocsr") else np.asarray(matrix)
    return bool(np.isfinite(values).all())


def _preprocessing_diagnostics(method_id: str, model: Any, X_train: pd.DataFrame,
                               X_validation: pd.DataFrame) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    if not isinstance(model, Pipeline):
        return None, []
    preprocessing = model.named_steps["preprocessing"]
    feature_engineer = preprocessing.named_steps["feature_engineering"]
    transformer = preprocessing.named_steps["preprocessor"]
    engineered_train = feature_engineer.transform(X_train)
    engineered_validation = feature_engineer.transform(X_validation)
    train_matrix = transformer.transform(engineered_train)
    validation_matrix = transformer.transform(engineered_validation)
    names = [str(value) for value in transformer.get_feature_names_out()]
    if train_matrix.shape[1] != len(names) or validation_matrix.shape[1] != len(names):
        raise ValueError(f"Transformed feature name/column mismatch for {method_id}")
    categorical = transformer.named_transformers_["categorical"]
    categories = categorical.categories_
    category_columns = transformer.transformers_[0][2]
    unknown_counts = {}
    for i, column in enumerate(category_columns):
        known = set(categories[i].tolist())
        # The categorical pipeline receives engineered inputs (e.g. day_period
        # and hour_workingday), so unknown-category diagnostics must compare
        # against the same transformed raw feature frame, not the 11-column input.
        unknown_counts[column] = int((~engineered_validation[column].isin(known)).sum())
    diagnostics = {"method_id": method_id, "strategy": "linear" if method_id == "linear_regression_cv" else "tree",
                   "raw_train_rows": len(X_train), "raw_validation_rows": len(X_validation),
                   "raw_feature_count": int(X_train.shape[1]), "engineered_feature_count": int(engineered_train.shape[1]),
                   "transformed_feature_count": int(train_matrix.shape[1]), "train_matrix_shape": list(train_matrix.shape),
                   "validation_matrix_shape": list(validation_matrix.shape), "train_matrix_type": type(train_matrix).__name__,
                   "validation_matrix_type": type(validation_matrix).__name__, "dtype": str(train_matrix.dtype),
                   "finite_train": _finite_matrix(train_matrix), "finite_validation": _finite_matrix(validation_matrix),
                   "unknown_validation_category_counts": unknown_counts,
                   "scaler_fitted_on_outer_train_only": method_id == "linear_regression_cv",
                   "feature_names_sha256": canonical_sha256(names)}
    return diagnostics, [{"method_id": method_id, "feature_index": i, "transformed_feature_name": name}
                         for i, name in enumerate(names)]


def _model_diagnostics(method_id: str, model: Any, feature_names: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if method_id == "linear_regression_cv":
        estimator = model.named_steps["estimator"]
        coefficients = np.asarray(estimator.coef_, dtype=float).reshape(-1)
        if len(coefficients) != len(feature_names) or not np.isfinite(coefficients).all():
            raise ValueError("Linear Regression coefficients do not align with transformed feature names")
        rows.append({"method_id": method_id, "diagnostic": "intercept", "value": float(estimator.intercept_), "status": "available"})
        rows.append({"method_id": method_id, "diagnostic": "coefficient_count", "value": int(len(coefficients)), "status": "available"})
        for name, coefficient in zip(feature_names, coefficients, strict=True):
            rows.append({"method_id": method_id, "diagnostic": "coefficient", "feature_name": name,
                         "value": float(coefficient), "status": "available"})
        return rows
    if not isinstance(model, Pipeline):
        rows.append({"method_id": method_id, "diagnostic": "model_complexity", "value": "constant/group means",
                     "status": "available", "reason": "baseline has no learned tree/coefficient diagnostics"})
        return rows
    estimator = model.named_steps["regressor"]
    if hasattr(estimator, "estimators_"):
        trees = np.asarray(estimator.estimators_, dtype=object).reshape(-1).tolist()
        tree_metrics = []
        for tree in trees:
            core = getattr(tree, "tree_", None)
            if core is not None:
                tree_metrics.append((int(core.max_depth), int(core.node_count), int(core.n_leaves)))
        rows.extend([
            {"method_id": method_id, "diagnostic": "estimator_count", "value": len(trees), "status": "available"},
            {"method_id": method_id, "diagnostic": "tree_depth_mean", "value": float(np.mean([x[0] for x in tree_metrics])), "status": "available"},
            {"method_id": method_id, "diagnostic": "tree_depth_min", "value": int(min(x[0] for x in tree_metrics)), "status": "available"},
            {"method_id": method_id, "diagnostic": "tree_depth_max", "value": int(max(x[0] for x in tree_metrics)), "status": "available"},
            {"method_id": method_id, "diagnostic": "node_count_mean", "value": float(np.mean([x[1] for x in tree_metrics])), "status": "available"},
            {"method_id": method_id, "diagnostic": "leaf_count_mean", "value": float(np.mean([x[2] for x in tree_metrics])), "status": "available"},
        ])
    else:
        rows.append({"method_id": method_id, "diagnostic": "tree_diagnostics", "value": None, "status": "unavailable",
                     "reason": "Estimator did not expose an estimators_ array"})
    if hasattr(estimator, "n_estimators_"):
        rows.append({"method_id": method_id, "diagnostic": "fitted_stage_count", "value": int(estimator.n_estimators_), "status": "available"})
    if hasattr(estimator, "train_score_"):
        scores = np.asarray(estimator.train_score_, dtype=float)
        if not np.isfinite(scores).all():
            raise ValueError("Gradient Boosting internal training loss contains nonfinite values")
        rows.append({"method_id": method_id, "diagnostic": "internal_training_loss_final", "value": float(scores[-1]),
                     "status": "available", "reason": "Estimator internal loss; not MAE/RMSE or validation loss"})
    if hasattr(estimator, "oob_improvement_"):
        values = np.asarray(estimator.oob_improvement_, dtype=float)
        rows.append({"method_id": method_id, "diagnostic": "oob_improvement_final", "value": float(values[-1]),
                     "status": "available", "reason": "Estimator-provided OOB improvement"})
    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_, dtype=float)
        if len(importances) != len(feature_names) or not np.isfinite(importances).all():
            raise ValueError(f"Feature importance does not align for {method_id}")
        rows.append({"method_id": method_id, "diagnostic": "feature_importance_sum", "value": float(importances.sum()), "status": "available"})
        for name, importance in zip(feature_names, importances, strict=True):
            rows.append({"method_id": method_id, "diagnostic": "feature_importance", "feature_name": name,
                         "value": float(importance), "status": "available", "reason": "Predictive importance, not causal evidence"})
    else:
        rows.append({"method_id": method_id, "diagnostic": "feature_importance", "value": None, "status": "unavailable",
                     "reason": "Estimator does not expose feature_importances_"})
    return rows


def _metric_vector(y_true: pd.Series, prediction: np.ndarray) -> dict[str, Any]:
    return calculate_regression_metrics(y_true, pd.Series(prediction, index=y_true.index, name="prediction"))


def _method_evaluation(method_id: str, model: Any, train: Mapping[str, Any], started_at: float,
                       fit_seconds: float, attempt_id: str) -> dict[str, Any]:
    validation_x: pd.DataFrame = train["validation_X"]
    validation_y: pd.Series = train["validation_y"]
    validation_meta: pd.DataFrame = train["validation_metadata"]
    state_before_predict = _state_fingerprint(model)
    predict_started = time.perf_counter()
    raw = np.asarray(model.predict(validation_x), dtype=np.float64)
    predict_seconds = time.perf_counter() - predict_started
    state_after_predict = _state_fingerprint(model)
    if state_before_predict != state_after_predict:
        raise AssertionError(f"Estimator/preprocessing state changed during predict for {method_id}")
    if raw.ndim != 1 or len(raw) != len(validation_x) or not np.isfinite(raw).all():
        raise ValueError(f"Prediction contract failed for {method_id}")
    clipped = np.maximum(raw, 0.0)
    if not np.isfinite(clipped).all() or (clipped < 0).any():
        raise ValueError(f"Clipped predictions invalid for {method_id}")
    raw_metrics, clipped_metrics = _metric_vector(validation_y, raw), _metric_vector(validation_y, clipped)
    if int(raw_metrics["n_samples"]) != VALIDATION_ROWS or int(clipped_metrics["n_samples"]) != VALIDATION_ROWS:
        raise ValueError("Metric sample count differs from outer validation")
    fallback = model.count_fallbacks(validation_x) if hasattr(model, "count_fallbacks") else None
    prep_diag, feature_records = _preprocessing_diagnostics(method_id, model, train["train_X"], validation_x)
    feature_names = [row["transformed_feature_name"] for row in feature_records]
    model_rows = _model_diagnostics(method_id, model, feature_names)
    prediction_rows = []
    for position, (index, metadata) in enumerate(validation_meta.iterrows()):
        timestamp = pd.Timestamp(metadata["timestamp"])
        actual = float(validation_y.loc[index])
        raw_value, clipped_value = float(raw[position]), float(clipped[position])
        residual = actual - clipped_value
        prediction_rows.append({
            "method_id": method_id, "configuration_fingerprint": model_configuration_fingerprint(method_id),
            "row_identifier": int(metadata["row_identifier"]), "timestamp": timestamp.isoformat(sep=" "),
            "forecast_origin": timestamp.normalize().isoformat(sep=" "), "forecast_hour_index": int(timestamp.hour),
            "actual": actual, "raw_prediction": raw_value, "clipped_prediction": clipped_value,
            "residual": residual, "absolute_error": abs(residual), "squared_error": residual * residual,
        })
    return {"method_id": method_id, "raw_metrics": raw_metrics, "clipped_metrics": clipped_metrics,
            "raw_prediction": raw, "clipped_prediction": clipped, "prediction_rows": prediction_rows,
            "prediction_diagnostics": {"method_id": method_id, "n_samples": len(raw),
                "negative_prediction_count": int((raw < 0).sum()), "negative_prediction_pct": float(100 * (raw < 0).mean()),
                "changed_by_clipping_count": int((raw != clipped).sum()), "raw_min": float(raw.min()),
                "raw_max": float(raw.max()), "raw_mean": float(raw.mean()), "clipped_min": float(clipped.min()),
                "clipped_max": float(clipped.max()), "clipped_mean": float(clipped.mean()),
                "fallback_count": None if fallback is None else int(fallback)},
            "preprocessing_diagnostics": prep_diag, "transformed_features": feature_records,
            "model_diagnostics": model_rows,
            "runtime": {"method_id": method_id, "fit_seconds": float(fit_seconds), "predict_seconds": float(predict_seconds),
                        "checkpoint_write_seconds": 0.0, "attempt_id": attempt_id,
                        "fit_predict_elapsed_seconds": float(time.perf_counter() - started_at)},
            "model": model, "fit_calls": 1, "predict_calls": 1}


# Bound to registry fingerprints at preflight, never guessed from method name.
_CURRENT_CONFIGURATION_FINGERPRINTS: dict[str, str] = {}


def model_configuration_fingerprint(method_id: str) -> str:
    try:
        return _CURRENT_CONFIGURATION_FINGERPRINTS[method_id]
    except KeyError as exc:
        raise RuntimeError("Configuration fingerprints must be bound by validated registry before evaluation") from exc


def _validate_scope(data: Mapping[str, Any]) -> list[dict[str, Any]]:
    checks = []
    if data["scoped_row_count"] != SCOPED_ROWS or data["outer_test_target_rows_parsed"] != 0:
        raise ValueError("Scoped loader row count or outer-test target access is invalid")
    if len(data["train_X"]) != TRAIN_ROWS or len(data["validation_X"]) != VALIDATION_ROWS:
        raise ValueError("Split counts do not match the confirmed temporal contract")
    checks.append({"check_id": "scoped_data_rows", "status": "PASS", "actual": SCOPED_ROWS, "expected": SCOPED_ROWS,
                   "evidence": "read_csv nrows=13915; no outer-test row values parsed"})
    checks.append({"check_id": "train_validation_boundaries", "status": "PASS", "actual": f"{data['train_metadata'].timestamp.min()}..{data['validation_metadata'].timestamp.max()}",
                   "expected": f"{TRAIN_START}..{VALIDATION_END}", "evidence": "typed timestamps from scoped records"})
    checks.append({"check_id": "unique_row_identity_and_alignment", "status": "PASS", "actual": "unique instant IDs; aligned X/y/metadata", "expected": "no duplicates or misalignment", "evidence": "scoped DataFrame indexes and metadata"})
    return checks


def _preflight() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    registry, verified, historical_handoff = _registry_and_sources()
    checks.append({"check_id": "historical_7f2_handoff_preserved", "status": "PASS", "evidence": "preparation true; historical research authorization remains false"})
    checks.extend(verified["source_acceptance_checks"])
    checks.append({"check_id": "eight_candidate_registry_and_configurations", "status": "PASS", "evidence": f"{len(registry)} IDs/configuration fingerprints matched source and factory"})
    schema = verified["schema"]
    if list(schema["raw_input_features"]) != list(CV_RAW_FEATURES) or len(schema["feature_groups"]["categorical"]) != 7 or len(schema["feature_groups"]["numerical"]) != 8 or len(schema["feature_groups"]["binary"]) != 3:
        raise ValueError("Confirmed 18-feature groups do not meet the locked schema")
    if set(schema["excluded_features"]) != {"is_rush_hour", "is_nonworking_peak"}:
        raise ValueError("CV exclusions differ from the confirmed 18-feature schema")
    checks.append({"check_id": "confirmed_feature_schema_18", "status": "PASS", "evidence": "11 raw + 7 derived; 7 categorical, 8 numerical, 3 binary"})
    dataset_sha, data_ok = _dataset_fingerprint_check()
    if not data_ok:
        raise ValueError(f"Processed dataset fingerprint mismatch: {dataset_sha}")
    checks.append({"check_id": "dataset_fingerprint", "status": "PASS", "actual": dataset_sha,
                   "expected": EXPECTED_DATASET_SHA256, "evidence": "SHA-256 over file bytes; no CSV parsing of outer-test values"})
    checks.append({"check_id": "outer_split_metadata", "status": "PASS", "evidence": verified["regions"]})
    _atomic_write_probe(OUTPUT_DIR)
    checks.append({"check_id": "atomic_output_write_probe", "status": "PASS", "evidence": "temporary file fsync + same-directory os.replace + read-back"})
    # Ensure the current CLI state is the user-authorized, single-step scope; user approval is recorded below.
    authorization_bundle = _write_authorization_artifacts(registry, verified, dataset_sha)
    checked_auth = _validate_authorization_artifacts(verified, dataset_sha)
    authorization_bundle["supplement"] = checked_auth["supplement"]
    checks.append({"check_id": "step_scoped_user_authorization", "status": "PASS", "evidence": USER_AUTH_SOURCE})
    checks.append({"check_id": "policy_and_candidate_eligibility_confirmed", "status": "PASS", "evidence": "new 7F.3 records bound to source authorization; historical 7F.1 proposal remains unchanged"})
    checks.append({"check_id": "outer_test_guard_and_selection_lock", "status": "PASS", "evidence": "test access=false; final selection/refit=false"})
    return registry, verified, authorization_bundle, checked_auth, {"checks": checks, "dataset_sha256": dataset_sha,
                                                                   "historical_handoff": historical_handoff}


def _atomic_execution_log(events: list[dict[str, Any]], run_id: str, config_fp: str) -> None:
    fit_calls = sum(int(event.get("fit_calls", 0)) for event in events)
    predict_calls = sum(int(event.get("predict_calls", 0)) for event in events)
    if fit_calls > RESEARCH_CALL_BUDGET or predict_calls > RESEARCH_CALL_BUDGET:
        raise RuntimeError("Research execution budget exceeded")
    _write_json_atomic(OUTPUT_DIR / "outer_validation_execution_log.json", {
        "step": "7F.3", "run_id": run_id, "scope": "authorized outer-train fit / outer-validation prediction only",
        "execution_configuration_fingerprint": config_fp, "events": events,
        "fit_calls": fit_calls, "predict_calls": predict_calls,
        "completed_logical_evaluations": len([event for event in events if event.get("status") == "checkpoint_complete"]),
        "outer_test_target_access": False, "final_model_selected": False, "academic_acceptance": False,
    })


def _checkpoint_path(method_id: str) -> Path:
    return OUTPUT_DIR / "checkpoints" / f"{method_id}.json"


def _checkpoint_expected(method_id: str, config_fp: str, contract_fp: str, registry_fp: str, dataset_sha: str) -> dict[str, Any]:
    return {"candidate_id": method_id, "fold_id": RESEARCH_FOLD_ID,
            "configuration_fingerprint": config_fp, "dataset_fingerprint": dataset_sha,
            "contract_fingerprint": contract_fp, "candidate_proposal_fingerprint": registry_fp}


def _record_from_checkpoint(payload: Mapping[str, Any], method_id: str, data: Mapping[str, Any]) -> dict[str, Any]:
    rows = payload["rows"]
    metadata, actual = data["validation_metadata"], data["validation_y"]
    expected_ids = metadata["row_identifier"].astype(int).tolist()
    expected_timestamps = metadata["timestamp"].tolist()
    validate_prediction_records(rows, expected_row_identifiers=expected_ids, expected_timestamps=expected_timestamps,
                                fold_start=VALIDATION_START, fold_end=VALIDATION_END)
    if len(rows) != VALIDATION_ROWS:
        raise ValueError(f"Checkpoint {method_id} has {len(rows)} predictions; expected {VALIDATION_ROWS}")
    raw, clipped = [], []
    for position, (row, (_, meta)) in enumerate(zip(rows, metadata.iterrows(), strict=True)):
        index = metadata.index[position]
        if float(row["actual"]) != float(actual.loc[index]):
            raise ValueError(f"Checkpoint actual mismatch for {method_id}, row {position}")
        raw.append(float(row["raw_prediction"])); clipped.append(float(row["clipped_prediction"]))
    raw_array, clipped_array = np.asarray(raw), np.asarray(clipped)
    raw_metrics, clipped_metrics = _metric_vector(actual, raw_array), _metric_vector(actual, clipped_array)
    stored = payload["fold_metrics"]
    for kind, observed in (("raw", raw_metrics), ("clipped", clipped_metrics)):
        for metric in ("mae", "rmse", "r2"):
            expected_value, actual_value = stored[kind].get(metric), observed.get(metric)
            if expected_value is None or actual_value is None:
                if expected_value is not actual_value:
                    raise ValueError(f"Stored undefined metric mismatch for {method_id}/{kind}/{metric}")
            elif not np.isclose(float(expected_value), float(actual_value), rtol=1e-10, atol=1e-10):
                raise ValueError(f"Stored metric mismatch for {method_id}/{kind}/{metric}")
    predictions = [{**row, "method_id": method_id} for row in rows]
    return {"method_id": method_id, "raw_metrics": raw_metrics, "clipped_metrics": clipped_metrics,
            "prediction_rows": predictions, "raw_prediction": raw_array, "clipped_prediction": clipped_array,
            "prediction_diagnostics": payload["diagnostics"]["prediction"],
            "preprocessing_diagnostics": payload["diagnostics"].get("preprocessing"),
            "transformed_features": payload["diagnostics"].get("transformed_features", []),
            "model_diagnostics": payload["diagnostics"].get("model_diagnostics", []),
            "runtime": payload["diagnostics"]["runtime"], "model": None, "reused": True,
            "checkpoint_sha256": payload["checkpoint_sha256"], "fit_calls": 0, "predict_calls": 0}


def _make_checkpoint(method_id: str, row: Mapping[str, Any], result: Mapping[str, Any],
                     data: Mapping[str, Any], verified: Mapping[str, Any],
                     auth_bundle: Mapping[str, Any], attempt_id: str) -> dict[str, Any]:
    config = auth_bundle["execution_configuration"]
    contract_fp = canonical_sha256({"policy": METRIC_POLICY, "execution": config,
                                    "schema_fingerprint": verified["schema_fingerprint"],
                                    "split_fingerprint": verified["split_fingerprint"]})
    rows = build_prediction_records(
        candidate_id=method_id, fold_id=RESEARCH_FOLD_ID,
        row_identifiers=data["validation_metadata"]["row_identifier"].astype(int).tolist(),
        timestamps=data["validation_metadata"]["timestamp"].tolist(),
        actual=data["validation_y"].to_numpy(dtype=float),
        raw_prediction=result["raw_prediction"], clipped_prediction=result["clipped_prediction"],
    )
    metrics = {"raw": result["raw_metrics"], "clipped": result["clipped_metrics"]}
    diagnostics = {"prediction": result["prediction_diagnostics"], "preprocessing": result["preprocessing_diagnostics"],
                   "transformed_features": result["transformed_features"], "model_diagnostics": result["model_diagnostics"],
                   "runtime": result["runtime"],
                   "provenance_fingerprints": {"dataset": data["source_csv_sha256"],
                       "split": verified["split_fingerprint"], "feature_schema": verified["schema_fingerprint"],
                       "candidate_registry": verified["registry_sha256"],
                       "metric_policy": canonical_sha256(METRIC_POLICY),
                       "execution_policy": auth_bundle["execution_configuration_fingerprint"]},
                   "scope": "research outer validation; no outer test"}
    return build_checkpoint_payload(
        candidate_id=method_id, fold_id=RESEARCH_FOLD_ID,
        configuration_fingerprint=str(row["configuration_fingerprint"]), dataset_fingerprint=str(data["source_csv_sha256"]),
        contract_fingerprint=contract_fp, candidate_proposal_fingerprint=str(verified["registry_sha256"]),
        attempt_id=attempt_id, rows=rows, fold_metrics=metrics, diagnostics=diagnostics,
    )


def _run_one(method_id: str, row: Mapping[str, Any], factory: Any, data: Mapping[str, Any],
             verified: Mapping[str, Any], auth_bundle: Mapping[str, Any], events: list[dict[str, Any]],
             run_id: str, config_fp: str, resume: bool) -> dict[str, Any]:
    path = _checkpoint_path(method_id)
    config = auth_bundle["execution_configuration"]
    contract_fp = canonical_sha256({"policy": METRIC_POLICY, "execution": config,
                                    "schema_fingerprint": verified["schema_fingerprint"],
                                    "split_fingerprint": verified["split_fingerprint"]})
    expected = _checkpoint_expected(method_id, str(row["configuration_fingerprint"]), contract_fp,
                                    str(verified["registry_sha256"]), str(data["source_csv_sha256"]))
    if path.exists():
        if not resume:
            raise FileExistsError(f"Checkpoint exists; use --resume after provenance checks: {path}")
        payload = read_checkpoint(path, expected=expected)
        result = _record_from_checkpoint(payload, method_id, data)
        physical_checkpoint_sha = _sha256_file(path)
        result["checkpoint_sha256"] = physical_checkpoint_sha
        result["checkpoint_payload_sha256"] = payload["checkpoint_sha256"]
        events.append({"method_id": method_id, "attempt_id": payload["attempt_id"], "status": "checkpoint_reused",
                       "fit_calls": 0, "predict_calls": 0, "checkpoint": str(path.relative_to(ROOT)),
                       "checkpoint_sha256": physical_checkpoint_sha,
                       "checkpoint_payload_sha256": payload["checkpoint_sha256"]})
        _atomic_execution_log(events, run_id, config_fp)
        return result

    fit_calls_used = sum(int(event.get("fit_calls", 0)) for event in events)
    predict_calls_used = sum(int(event.get("predict_calls", 0)) for event in events)
    if fit_calls_used >= RESEARCH_CALL_BUDGET or predict_calls_used >= RESEARCH_CALL_BUDGET:
        raise RuntimeError("No remaining authorized fit/predict budget for an incomplete method")
    attempt_id = f"7f3-{method_id}-{run_id}"
    event = {"method_id": method_id, "attempt_id": attempt_id, "status": "started", "fit_calls": 0,
             "predict_calls": 0, "started_at_utc": datetime.now(timezone.utc).isoformat()}
    events.append(event); _atomic_execution_log(events, run_id, config_fp)
    model = factory()
    _compare_estimator_configuration(method_id, model, row)
    train_x, train_y = data["train_X"], data["train_y"]
    if not train_x.index.equals(train_y.index):
        raise ValueError("Outer-train X/y alignment failed immediately before fit")
    # Count a call immediately before entering estimator.fit; even a thrown fit consumes the authorized call.
    event["fit_calls"] = 1; event["fit_started_at_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_execution_log(events, run_id, config_fp)
    started = time.perf_counter()
    try:
        model.fit(train_x, train_y)
        fit_seconds = time.perf_counter() - started
        event["fit_seconds"] = float(fit_seconds); event["fit_status"] = "completed"
        check_is_fitted(model)
        _compare_estimator_configuration(method_id, model, row)
        event["predict_calls"] = 1; event["predict_started_at_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_execution_log(events, run_id, config_fp)
        result = _method_evaluation(method_id, model, data, started_at=started, fit_seconds=fit_seconds, attempt_id=attempt_id)
        event["predict_seconds"] = result["runtime"]["predict_seconds"]; event["predict_status"] = "completed"
        event["status"] = "predicted_checkpoint_pending"; _atomic_execution_log(events, run_id, config_fp)
        checkpoint = _make_checkpoint(method_id, row, result, data, verified, auth_bundle, attempt_id)
        checkpoint_started = time.perf_counter()
        digest = write_checkpoint_atomic(path, checkpoint)
        checkpoint_seconds = time.perf_counter() - checkpoint_started
        payload = read_checkpoint(path, expected=expected)
        result["runtime"]["checkpoint_write_seconds"] = float(checkpoint_seconds)
        # Checkpoint stores the pre-write timing record; preserve write duration in execution accounting.
        event["checkpoint_write_seconds"] = float(checkpoint_seconds)
        event["checkpoint_sha256"] = digest; event["checkpoint"] = str(path.relative_to(ROOT))
        result["checkpoint_sha256"] = digest
        result["checkpoint_payload_sha256"] = payload["checkpoint_sha256"]
        result["runtime"]["attempt_id"] = attempt_id
        result["runtime"]["fit_seconds"] = float(fit_seconds)
        result["runtime"]["predict_seconds"] = float(event["predict_seconds"])
        result["checkpoint_payload"] = payload
        result["reused"] = False
        # Validate that persisted records retain independent row/time/actual identity before completion.
        _record_from_checkpoint(payload, method_id, data)
        event["status"] = "checkpoint_complete"; event["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_execution_log(events, run_id, config_fp)
        return result
    except Exception as exc:
        event["status"] = "failed"; event["error_type"] = type(exc).__name__; event["error"] = str(exc)
        event["failed_at_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_execution_log(events, run_id, config_fp)
        raise


def _result_tables(results: list[dict[str, Any]], cv_rows: list[dict[str, Any]], data: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    metrics, predictions, prediction_diag, prep_diag, transformed, model_diag, runtimes = [], [], [], [], [], [], []
    for item in results:
        for kind in ("raw", "clipped"):
            value = item[f"{kind}_metrics"]
            metrics.append({"method_id": item["method_id"], "split": "outer_validation", "prediction_type": kind,
                            "n_samples": value["n_samples"], "mae": value["mae"], "rmse": value["rmse"],
                            "r2": value["r2"], "r2_status": value["r2_status"],
                            "r2_undefined_reason": None if value["r2_status"] == "defined" else value["r2_status"],
                            "evaluation_scope": "outer validation only"})
        prediction_diag.append(item["prediction_diagnostics"])
        if item.get("preprocessing_diagnostics"):
            prep_diag.append(item["preprocessing_diagnostics"])
        transformed.extend(item.get("transformed_features", []))
        model_diag.extend(item.get("model_diagnostics", []))
        runtimes.append({"method_id": item["method_id"], **item["runtime"],
                         "runtime_scope": "research fit/predict/checkpoint; environment-specific"})
    prediction_rows = [row for item in results for row in item["prediction_rows"]]
    baseline_metrics = {item["method_id"]: item["clipped_metrics"] for item in results
                        if item["method_id"] in {"global_mean", "hourly_mean", "hour_workingday_mean"}}
    improvements = []
    for item in results:
        for baseline_id, baseline in baseline_metrics.items():
            improvement = calculate_mae_improvement(baseline["mae"], item["clipped_metrics"]["mae"])
            improvements.append({"method_id": item["method_id"], "reference_method_id": baseline_id,
                                 "reference_mae": baseline["mae"], "candidate_mae": item["clipped_metrics"]["mae"],
                                 "improvement_pct": improvement["improvement_pct"],
                                 "improvement_status": improvement["status"], "scope": "outer validation clipped MAE"})
    hourly_mae = baseline_metrics["hourly_mean"]["mae"]
    target = hourly_mae * 0.8
    assessments = []
    for item in results:
        improvement = calculate_mae_improvement(hourly_mae, item["clipped_metrics"]["mae"])
        assessments.append({"method_id": item["method_id"], "hourly_mean_outer_validation_mae": hourly_mae,
                            "target_mae_20pct_reduction": target, "candidate_clipped_mae": item["clipped_metrics"]["mae"],
                            "improvement_pct": improvement["improvement_pct"], "improvement_status": improvement["status"],
                            "achieved_20pct_reduction": item["clipped_metrics"]["mae"] <= target,
                            "scope": "outer validation; not test or final research success"})
    cv_by_id = {row["method_id"]: row for row in cv_rows}
    comparison = []
    for item in results:
        cv = cv_by_id[item["method_id"]]
        comparison.append({"method_id": item["method_id"], "mean_fold_clipped_cv_mae": cv["mean_fold_clipped_mae"],
                           "cv_population_sd_mae": cv["population_sd_mae_ddof0"],
                           "outer_validation_clipped_mae": item["clipped_metrics"]["mae"],
                           "outer_validation_clipped_rmse": item["clipped_metrics"]["rmse"],
                           "outer_validation_clipped_r2": item["clipped_metrics"]["r2"],
                           "outer_validation_raw_mae": item["raw_metrics"]["mae"],
                           "source_cv_provenance": cv["source_provenance"],
                           "comparison_scope_note": "CV and outer validation are separate evaluations; no selection made"})
    return {"metrics": metrics, "predictions": prediction_rows, "prediction_diagnostics": prediction_diag,
            "preprocessing_diagnostics": prep_diag, "transformed_features": transformed,
            "baseline_comparison": improvements, "cv_comparison": comparison,
            "target_assessment": assessments, "model_diagnostics": model_diag, "runtime": runtimes}


def _integrity_checks(results: list[dict[str, Any]], tables: Mapping[str, list[dict[str, Any]]],
                      data: Mapping[str, Any], expected_fps: Mapping[str, str],
                      events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    def add(check: str, passed: bool, evidence: str) -> None:
        rows.append({"check_id": check, "status": "PASS" if passed else "FAIL", "evidence": evidence})
    ids = [item["method_id"] for item in results]
    add("eight_unique_method_evaluations", ids == list(REQUIRED_METHODS) and len(set(ids)) == 8, str(ids))
    add("eight_validated_research_checkpoints", all(item.get("checkpoint_sha256") for item in results),
        f"{sum(bool(item.get('checkpoint_sha256')) for item in results)} checkpoints verified")
    add("prediction_identity_count", len(tables["predictions"]) == 8 * VALIDATION_ROWS,
        f"{len(tables['predictions'])} rows; expected {8*VALIDATION_ROWS}")
    pair_keys = [(row["method_id"], row["row_identifier"]) for row in tables["predictions"]]
    add("unique_method_row_pairs", len(pair_keys) == len(set(pair_keys)), f"{len(pair_keys)} pairs")
    method_counts = {method: sum(row["method_id"] == method for row in tables["predictions"]) for method in REQUIRED_METHODS}
    add("3478_predictions_each_method", all(value == VALIDATION_ROWS for value in method_counts.values()), str(method_counts))
    timestamp_sets = {method: {row["timestamp"] for row in tables["predictions"] if row["method_id"] == method} for method in REQUIRED_METHODS}
    aligned_timestamps = all(timestamp_sets[REQUIRED_METHODS[0]] == timestamp_sets[method] for method in REQUIRED_METHODS)
    add("same_timestamps_all_methods", aligned_timestamps, f"{len(timestamp_sets[REQUIRED_METHODS[0]])} common timestamps")
    actual_by_stamp: dict[str, float] = {}
    actual_aligned = True
    for row in tables["predictions"]:
        ts = row["timestamp"]
        if ts in actual_by_stamp and actual_by_stamp[ts] != row["actual"]: actual_aligned = False
        actual_by_stamp[ts] = row["actual"]
    add("actual_alignment_all_methods", actual_aligned, f"{len(actual_by_stamp)} unique actual timestamp pairs")
    validation_meta = data["validation_metadata"].reset_index(drop=True)
    expected_id_stamp = list(zip(validation_meta["row_identifier"].astype(int),
                                 validation_meta["timestamp"].map(lambda t: pd.Timestamp(t).isoformat(sep=" ")), strict=True))
    observed_id_stamp = list(zip([int(row["row_identifier"]) for row in tables["predictions"] if row["method_id"] == REQUIRED_METHODS[0]],
                                 [row["timestamp"] for row in tables["predictions"] if row["method_id"] == REQUIRED_METHODS[0]], strict=True))
    add("row_identifier_timestamp_alignment", observed_id_stamp == expected_id_stamp, "actual row IDs/timestamps compared with scoped validation metadata in order")
    forecast_ok = all(row["forecast_origin"] == pd.Timestamp(row["timestamp"]).normalize().isoformat(sep=" ") and
                      int(row["forecast_hour_index"]) == pd.Timestamp(row["timestamp"]).hour for row in tables["predictions"])
    add("forecast_origin_and_hour_index", forecast_ok, "origin midnight and hour index 0-23 derived from typed validation timestamp")
    clipping_ok = all(float(row["clipped_prediction"]) == max(float(row["raw_prediction"]), 0.0) for row in tables["predictions"])
    add("clipping_formula", clipping_ok, "all 27,824 rows recomputed")
    residual_ok = all(np.isclose(float(row["residual"]), float(row["actual"])-float(row["clipped_prediction"]), rtol=0, atol=1e-12) and
                      np.isclose(float(row["absolute_error"]), abs(float(row["residual"])), rtol=0, atol=1e-12) and
                      np.isclose(float(row["squared_error"]), float(row["residual"])**2, rtol=1e-12, atol=1e-12)
                      for row in tables["predictions"])
    add("residual_absolute_squared_error", residual_ok, "actual - clipped_prediction convention; all rows recomputed")
    metric_lookup = {(row["method_id"], row["prediction_type"]): row for row in tables["metrics"]}
    metric_ok = True; max_diff = 0.0
    for item in results:
        for kind, pred_key in (("raw", "raw_prediction"), ("clipped", "clipped_prediction")):
            recomputed = _metric_vector(data["validation_y"], item[pred_key])
            reported = item[f"{kind}_metrics"]
            for metric in ("mae", "rmse", "r2"):
                a, b = recomputed.get(metric), reported.get(metric)
                if a is None or b is None:
                    metric_ok &= a is b
                else:
                    diff = abs(float(a)-float(b)); max_diff = max(max_diff, diff)
                    metric_ok &= bool(np.isclose(float(a), float(b), rtol=1e-12, atol=1e-12))
    add("metric_recomputation", bool(metric_ok), f"max absolute recomputation difference={max_diff:.17g}")
    add("metric_rows_16", len(tables["metrics"]) == 16, f"{len(tables['metrics'])} raw/clipped rows")
    add("configuration_fingerprints", all(expected_fps.get(item["method_id"]) for item in results), "all method IDs bound to locked registry fingerprints")
    add("outer_test_target_isolation", data["outer_test_target_rows_parsed"] == 0 and data["scoped_row_count"] == SCOPED_ROWS,
        "nrows=13915; no test values parsed")
    fit_calls = sum(int(event.get("fit_calls", 0)) for event in events)
    predict_calls = sum(int(event.get("predict_calls", 0)) for event in events)
    checkpoint_count = sum(event.get("status") == "checkpoint_complete" for event in events)
    completed_method_ids = [event.get("method_id") for event in events if event.get("status") == "checkpoint_complete"]
    lr_fit_attempts = sum(event.get("method_id") == "linear_regression_cv" and int(event.get("fit_calls", 0)) > 0 for event in events)
    retry_count = lr_fit_attempts - 1
    add("fit_predict_budget", fit_calls <= RESEARCH_CALL_BUDGET and predict_calls <= RESEARCH_CALL_BUDGET
        and checkpoint_count == LOGICAL_EVALUATION_BUDGET and set(completed_method_ids) == set(REQUIRED_METHODS)
        and len(completed_method_ids) == LOGICAL_EVALUATION_BUDGET and retry_count == 1,
        f"historical attempts: fits={fit_calls}/{RESEARCH_CALL_BUDGET}, predicts={predict_calls}/{RESEARCH_CALL_BUDGET}; completed checkpoints={checkpoint_count}/{LOGICAL_EVALUATION_BUDGET}; Linear Regression retries={retry_count}")
    return rows


def _write_report(results: list[dict[str, Any]], tables: dict[str, list[dict[str, Any]]],
                  checks: list[dict[str, Any]], data: Mapping[str, Any], verified: Mapping[str, Any],
                  auth_bundle: Mapping[str, Any], preflight: Mapping[str, Any], events: list[dict[str, Any]],
                  *, resume: bool, output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    if any(row["status"] != "PASS" for row in checks):
        raise ValueError("Cannot mark outer validation complete: one or more integrity checks failed")
    csv_names = {
        "metrics": "outer_validation_metrics.csv", "predictions": "outer_validation_predictions.csv",
        "prediction_diagnostics": "outer_validation_prediction_diagnostics.csv",
        "preprocessing_diagnostics": "outer_validation_preprocessing_diagnostics.csv",
        "transformed_features": "outer_validation_transformed_feature_names.csv",
        "baseline_comparison": "outer_validation_baseline_comparison.csv", "cv_comparison": "outer_validation_cv_comparison.csv",
        "target_assessment": "outer_validation_target_assessment.csv", "model_diagnostics": "outer_validation_model_diagnostics.csv",
        "runtime": "outer_validation_runtime.csv",
    }
    for key, name in csv_names.items():
        _write_csv(output_dir / name, tables[key])
    checkpoint_rows = []
    for item in results:
        checkpoint_rows.append({"method_id": item["method_id"], "checkpoint": str(_checkpoint_path(item["method_id"]).relative_to(ROOT)),
                                "checkpoint_sha256": item["checkpoint_sha256"],
                                "checkpoint_payload_sha256": item.get("checkpoint_payload_sha256"),
                                "row_count": len(item["prediction_rows"]),
                                "status": "complete", "resume_reused": bool(item.get("reused", False))})
    _write_csv(output_dir / "outer_validation_checkpoint_inventory.csv", checkpoint_rows)
    _write_csv(output_dir / "outer_validation_execution_attempts.csv", events)
    _write_csv(output_dir / "outer_validation_integrity_checks.csv", checks)
    _write_csv(output_dir / "outer_validation_preflight_checks.csv", preflight["checks"])
    hourly_mae = next(item["clipped_metrics"]["mae"] for item in results if item["method_id"] == "hourly_mean")
    fit_calls = sum(int(event.get("fit_calls", 0)) for event in events)
    predict_calls = sum(int(event.get("predict_calls", 0)) for event in events)
    completed = len([event for event in events if event.get("status") == "checkpoint_complete"])
    report = {
        "step": "7F.3", "outer_validation_evaluation_complete": True,
        "confirmed_policy_reference": "final_model_selection_policy_confirmed.json",
        "authorization_reference": "outer_validation_execution_authorization.json",
        "authorization_supplement_reference": AUTHORIZATION_SUPPLEMENT_PATH.name,
        "authorization_scope": "eight logical evaluations; at most nine physical fit/predict calls each after one authorized Linear Regression retry; no test, final selection or refit",
        "dataset_fingerprint_sha256": preflight["dataset_sha256"], "dataset_hash_method": "SHA-256 over complete file bytes; outer-test CSV fields were not parsed",
        "split_fingerprint": verified["split_fingerprint"], "feature_schema_fingerprint": verified["schema_fingerprint"],
        "candidate_registry_fingerprint": verified["registry_sha256"], "configuration_fingerprints": auth_bundle["execution_configuration"]["training_configuration_fingerprints"],
        "scoped_data": {"rows_materialized": data["scoped_row_count"], "train_rows": len(data["train_X"]),
                        "validation_rows": len(data["validation_X"]), "outer_test_target_rows_parsed": 0,
                        "train_start": TRAIN_START, "train_end": TRAIN_END,
                        "validation_start": VALIDATION_START, "validation_end": VALIDATION_END},
        "method_ids": list(REQUIRED_METHODS), "logical_evaluations_completed": completed,
        "execution_accounting": {"logical_evaluation_budget": LOGICAL_EVALUATION_BUDGET,
                                 "research_fit_calls": fit_calls, "research_predict_calls": predict_calls,
                                 "authorized_fit_budget": RESEARCH_CALL_BUDGET, "authorized_predict_budget": RESEARCH_CALL_BUDGET,
                                 "authorized_retry": {"method_id": "linear_regression_cv", "fit_calls": 1, "predict_calls": 1,
                                                       "source": SUPPLEMENT_AUTH_SOURCE},
                                 "failed_attempts": [event for event in events if event.get("status") == "failed"],
                                 "resume_reuses": sum(event.get("status") == "checkpoint_reused" for event in events),
                                 "synthetic_fit_predicts_excluded": True},
        "metrics": tables["metrics"], "baseline_comparison": tables["baseline_comparison"],
        "cv_comparison": tables["cv_comparison"], "target_assessment": tables["target_assessment"],
        "hourly_mean_outer_validation_mae": hourly_mae, "outer_validation_20pct_target_mae": hourly_mae * 0.8,
        "prediction_rows": len(tables["predictions"]), "unique_prediction_identities": len(tables["predictions"]),
        "metric_rows": len(tables["metrics"]), "checkpoint_count": len(checkpoint_rows),
        "integrity_checks": {"PASS": sum(row["status"] == "PASS" for row in checks),
                             "FAIL": sum(row["status"] == "FAIL" for row in checks),
                             "PENDING": sum(row["status"] == "PENDING" for row in checks), "checks": checks},
        "preprocessing_diagnostics": tables["preprocessing_diagnostics"], "model_diagnostics": tables["model_diagnostics"],
        "runtime": tables["runtime"], "execution_events": events,
        "environment": auth_bundle["execution_configuration"]["environment"],
        "limitations": ["Outer validation was used for initial Step 6 evaluation and is not an untouched test.",
                        "CV tuned ranking has selection bias; no more tuning was performed.",
                        "Observed historical weather is not forecast weather available at forecast origin.",
                        "Gap=0 relies on the group-confirmed but vendor-unverified label-availability assumption.",
                        "The 18-feature CV schema is not final academic feature selection.",
                        "Results concern Capital Bikeshare in Washington, D.C., 2011-2012; they do not validate Vietnam or 2026-2028 forecasts."],
        "test_protection": {"outer_test_target_access": False, "test_evaluated": False,
                            "test_execution_authorized": False, "final_model_selection": False, "refit": False},
        "flags": {"outer_validation_evaluated": True, "test_evaluated": False,
                  "final_model_selected": False, "final_model_refitted": False,
                  "operational_readiness": False, "academic_acceptance": False},
        "report_rebuilt_from_checkpoints": bool(resume),
        "outputs": sorted(list(csv_names.values()) + ["outer_validation_checkpoint_inventory.csv",
                         "outer_validation_execution_attempts.csv", "outer_validation_integrity_checks.csv",
                         "outer_validation_preflight_checks.csv", "outer_validation_execution_log.json",
                         "outer_validation_evaluation_report.json", "step7f4_handoff.json"]),
    }
    _strict_write(output_dir / "outer_validation_evaluation_report.json", report)
    handoff = {
        "step": "7F.4 handoff", "outer_validation_evaluation_complete": True, "outer_validation_evaluated": True,
        "selection_policy_approved": True, "candidate_eligibility_approved": True,
        "ready_for_final_model_selection": True, "research_authorization_scope": "7F.3 execution only; does not authorize refit or test",
        "final_model_selected": False, "final_model_refitted": False, "test_evaluated": False,
        "ready_for_test_execution": False, "operational_readiness": False, "academic_acceptance": False,
        "methods_evaluated": list(REQUIRED_METHODS), "completed_logical_evaluations": completed,
        "research_fit_calls": fit_calls, "research_predict_calls": predict_calls,
        "authorized_fit_call_budget": RESEARCH_CALL_BUDGET, "authorized_predict_call_budget": RESEARCH_CALL_BUDGET,
        "authorized_retry_method_id": "linear_regression_cv", "authorized_retry_count": 1,
        "checkpoint_inventory": "outer_validation_checkpoint_inventory.csv",
        "evaluation_report": "outer_validation_evaluation_report.json",
        "pending_group_work": ["Review outer-validation evidence and write academic interpretation.",
                                "Apply the confirmed selection protocol only in Step 7F.4.",
                                "Keep the outer test protected until its separately authorized step."]}
    _strict_write(output_dir / "step7f4_handoff.json", handoff)
    return report


def run_outer_validation(*, resume: bool = False, rebuild_report: bool = False) -> dict[str, Any]:
    global _CURRENT_CONFIGURATION_FINGERPRINTS
    registry, verified, auth_bundle, checked_auth, preflight = _preflight()
    _CURRENT_CONFIGURATION_FINGERPRINTS = {str(row["method_id"]): str(row["configuration_fingerprint"]) for row in registry}
    authorization = checked_auth["authorization"]
    if not _sha256_file(DATA_PATH) == authorization["dataset_fingerprint"]:
        raise ValueError("Dataset bytes changed after authorization record creation")
    # This is the only data-reading path: header plus nrows=13,915, with target fields after the validation boundary untouched.
    data = guarded_scoped_load(checked_auth["guard_flags"], authorization["dataset_fingerprint"])
    preflight["checks"].extend(_validate_scope(data))
    factories = _fresh_factory_map(registry)
    rows_by_id = {str(row["method_id"]): row for row in registry}
    run_id = "resume-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") if (resume or rebuild_report) else datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%SZ")
    log_path = OUTPUT_DIR / "outer_validation_execution_log.json"
    if log_path.exists():
        existing_log = _strict_json(log_path)
        if existing_log.get("execution_configuration_fingerprint") != auth_bundle["execution_configuration_fingerprint"]:
            raise ValueError("Existing execution log fingerprint does not match current authorization")
        events = list(existing_log.get("events", []))
    else:
        events = []
    results = []
    for method_id in REQUIRED_METHODS:
        row = rows_by_id[method_id]
        if rebuild_report and not _checkpoint_path(method_id).is_file():
            raise FileNotFoundError(f"Cannot rebuild report: missing completed checkpoint for {method_id}")
        results.append(_run_one(method_id, row, factories[method_id], data, verified, auth_bundle,
                                events, run_id, auth_bundle["execution_configuration_fingerprint"],
                                resume=bool(resume or rebuild_report)))
    tables = _result_tables(results, verified["cv_comparison_rows"], data)
    checks = _integrity_checks(results, tables, data, _CURRENT_CONFIGURATION_FINGERPRINTS, events)
    report = _write_report(results, tables, checks, data, verified, auth_bundle, preflight, events,
                           resume=bool(resume or rebuild_report))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Step-scoped outer-validation evaluation")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true", help="Validate authorization and scope without model fit/predict")
    group.add_argument("--run-evaluation", action="store_true", help="Run the eight currently authorized outer-validation evaluations")
    group.add_argument("--resume", action="store_true", help="Resume only valid checkpoints under the same fingerprints")
    group.add_argument("--rebuild-report", action="store_true", help="Rebuild reports from all eight valid checkpoints without fit/predict")
    args = parser.parse_args(argv)
    if args.preflight:
        registry, verified, auth, checked, preflight = _preflight()
        data = guarded_scoped_load(checked["guard_flags"], auth["authorization"]["dataset_fingerprint"])
        scope_checks = _validate_scope(data)
        print(f"Preflight PASS: {len(registry)} methods; loaded {data['scoped_row_count']} authorized train/validation rows only; no fit/predict performed.")
        return 0
    report = run_outer_validation(resume=args.resume, rebuild_report=args.rebuild_report)
    print(f"7F.3 complete: {report['logical_evaluations_completed']} methods; research fit={report['execution_accounting']['research_fit_calls']}, predict={report['execution_accounting']['research_predict_calls']}; test access=0; final model selected=false.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
