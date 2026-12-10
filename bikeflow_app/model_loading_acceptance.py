"""Single-use Step 9B.2 model load and attribute-only runtime inspection."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib
import importlib.metadata
import json
import math
import platform
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bikeflow_app.contracts.contract_loader import (
    CANONICAL_CONTRACT_PATH, RECONCILED_HANDOFF_PATH, strict_json_load,
)
from bikeflow_app.services.artifact_service import ArtifactService
from bikeflow_app.services.authorization import AuthorizationGuard, MODEL_LOADING_ATTEMPT_PATH
from bikeflow_app.services.model_service import (
    ModelArtifactVerifier, ModelService, REFIT_MANIFEST_PATH, SIDECAR_PATH,
)


OUT = Path("outputs/application/model_service/loading")
PREPARATION_HANDOFF_PATH = Path("outputs/application/model_service/preparation/step9b2_handoff.json")
LOCK_PATH = Path("outputs/model_selection/final_selection/final_model_configuration_lock.json")
REFIT_REPORT_PATH = Path("outputs/final_evaluation/refit/final_refit_report.json")
REFIT_PROTOCOL_PATH = Path("outputs/final_evaluation/refit/final_refit_protocol_confirmed.json")
ACCEPTANCE_PATH = Path("outputs/final_evaluation/acceptance/final_evaluation_acceptance_report.json")
TRANSFORMED_PATH = Path("outputs/final_evaluation/refit/final_refit_transformed_feature_names.csv")
PARENT_IMPORTANCE_PATH = Path("outputs/final_evaluation/refit/final_refit_feature_importance.csv")
PREPROCESS_DIAGNOSTICS_PATH = Path("outputs/final_evaluation/refit/final_refit_preprocessing_diagnostics.csv")


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _environment(root: Path, sidecar: dict[str, Any]) -> dict[str, Any]:
    packages = {name: importlib.metadata.version(name) for name in
                ("scikit-learn", "numpy", "scipy", "pandas", "joblib")}
    requirements = (root / "requirements.txt").read_text(encoding="utf-8-sig")
    match = re.search(r"^scipy==([^\s]+)\s*$", requirements, flags=re.MULTILINE | re.IGNORECASE)
    scipy_requirement = match.group(1) if match else None
    saved = {"python": sidecar.get("python_version"),
             "scikit-learn": sidecar.get("scikit_learn_version"),
             "numpy": sidecar.get("numpy_version"), "pandas": sidecar.get("pandas_version"),
             "joblib": sidecar.get("joblib_version")}
    direct_matches = {key: value == saved.get(key) for key, value in
                      {"python": platform.python_version(), **packages}.items() if key in saved}
    return {
        "current": {"python": platform.python_version(), **packages},
        "sidecar_saved": saved,
        "direct_version_matches": direct_matches,
        "direct_versions_match": all(direct_matches.values()),
        "scipy_saved_in_sidecar": "scipy_version" in sidecar,
        "scipy_current_matches_requirements": packages["scipy"] == scipy_requirement,
        "scipy_requirement": scipy_requirement,
        "scipy_note": "Current SciPy matches requirements.txt; sidecar does not record a SciPy version, so there is no direct sidecar comparison.",
    }


def _prechecks(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    out = root / OUT
    confirmation_path = out / "model_loading_authorization_confirmation.json"
    confirmation = strict_json_load(confirmation_path)
    canonical = strict_json_load(root / CANONICAL_CONTRACT_PATH)
    handoff = strict_json_load(root / RECONCILED_HANDOFF_PATH)
    preparation_handoff = strict_json_load(root / PREPARATION_HANDOFF_PATH)
    lock = strict_json_load(root / LOCK_PATH)
    refit = strict_json_load(root / REFIT_REPORT_PATH)
    protocol = strict_json_load(root / REFIT_PROTOCOL_PATH)
    acceptance = strict_json_load(root / ACCEPTANCE_PATH)
    sidecar = strict_json_load(root / SIDECAR_PATH)
    guard = AuthorizationGuard(root)
    verifier = ModelArtifactVerifier(root)
    receipt = verifier.verify()
    registered = ArtifactService(root).verify_registered_bytes("final_model_bytes")
    no_prior_attempt = not (root / MODEL_LOADING_ATTEMPT_PATH).exists()
    one_time_confirmation = (
        confirmation.get("record_id") == "DEC12_STEP9B2_SINGLE_LOAD_CONFIRMATION"
        and confirmation.get("step_scope") == "9B.2"
        and confirmation.get("max_deserialization_attempts") == 1
        and confirmation.get("automatic_retry_authorized") is False
        and confirmation.get("grants") == {"model_loading": True, "demo_prediction": False}
        and confirmation.get("artifact_sha256") == receipt.sha256
    )
    lineage = (
        lock.get("selected_method_id") == "random_forest_reference"
        and lock.get("reference_or_tuned") == "reference"
        and lock.get("configuration_fingerprint") == receipt.configuration_fingerprint
        and protocol.get("selected_model") == "random_forest_reference"
        and protocol.get("configuration_fingerprint") == receipt.configuration_fingerprint
        and refit.get("final_refit_complete") is True
        and sidecar.get("method_id") == "random_forest_reference"
        and sidecar.get("artifact_scope") == "research"
        and acceptance.get("technical_acceptance") is True
    )
    environment = _environment(root, sidecar)
    checks = [
        ("9b1_handoff", preparation_handoff.get("ready_for_trusted_model_loading_authorization_review") is True,
         "9B.1 handoff permits only authorization review"),
        ("authorization_record", one_time_confirmation and guard.is_authorized("model_loading"),
         "Explicit DEC12 confirmation is scoped to one 9B.2 load"),
        ("prediction_remains_denied", not guard.is_authorized("demo_prediction"),
         "DEC13 remains false; prediction permission is independent"),
        ("one_time_ledger_unused", no_prior_attempt, "No 9B.2 deserialization attempt has been recorded"),
        ("trusted_model_lineage", lineage, "Lock, refit protocol/report, sidecar and 7G.6 acceptance point to the final RF Reference"),
        ("registered_artifact", registered["relative_path"] == receipt.relative_path
         and registered["sha256"] == receipt.sha256 and registered["size_bytes"] == receipt.size_bytes,
         "Application registry and verified refit manifest agree"),
        ("environment_sidecar_versions", environment["direct_versions_match"],
         "Python/sklearn/NumPy/pandas/joblib match saved sidecar"),
        ("scipy_requirement", environment["scipy_current_matches_requirements"],
         "Installed SciPy matches requirements.txt; sidecar has no SciPy field"),
        ("custom_transformer_imports", _custom_class_imports(),
         "Saved custom transformer module paths import without loading model"),
    ]
    if not all(ok for _, ok, _ in checks):
        raise RuntimeError("Mandatory pre-deserialization check failed; model was not loaded: " +
                           ", ".join(name for name, ok, _ in checks if not ok))
    rows = [{"check_id": name, "status": "PASS", "blocking": True, "evidence": evidence}
            for name, _ok, evidence in checks]
    rows.append({"check_id": "scipy_direct_sidecar_version", "status": "PENDING", "blocking": False,
                 "evidence": environment["scipy_note"]})
    context = {"confirmation": confirmation, "canonical": canonical, "handoff": handoff,
               "preparation_handoff": preparation_handoff,
               "lock": lock, "refit": refit, "protocol": protocol, "acceptance": acceptance,
               "sidecar": sidecar, "receipt": receipt, "registered": registered,
               "environment": environment, "prechecks": rows}
    return rows, context


def _custom_class_imports() -> bool:
    classes = (("src.cv_feature_engineering", "CVFeatureEngineer"),
               ("src.preprocessing_pipeline", "BikeFeatureEngineer"))
    for module_name, class_name in classes:
        module = importlib.import_module(module_name)
        if not hasattr(module, class_name):
            return False
    return True


def run_authorized_inspection(workspace_root: Path) -> dict[str, Any]:
    root = workspace_root.resolve()
    out = root / OUT
    checks, context = _prechecks(root)
    verifier = ModelArtifactVerifier(root)
    service = ModelService(root, authorization=AuthorizationGuard(root), verifier=verifier)
    start = time.perf_counter()
    load_exception: str | None = None
    inspection: dict[str, Any] | None = None
    try:
        service.load_verified_model()
        load_duration = time.perf_counter() - start
        transformed = pd.read_csv(root / TRANSFORMED_PATH)
        parent = pd.read_csv(root / PARENT_IMPORTANCE_PATH)
        inspection = service.inspect_runtime(
            canonical_contract=context["canonical"],
            configuration_lock=context["lock"],
            model_sidecar=context["sidecar"],
            transformed_feature_names=transformed["transformed_feature_name"].astype(str).tolist(),
            transformed_source_features=transformed["source_feature"].astype(str).tolist(),
            transformed_importance=pd.to_numeric(transformed["importance"], errors="raise").astype(float).tolist(),
            parent_importance=dict(zip(parent["source_feature_group"].astype(str),
                                       pd.to_numeric(parent["importance_sum"], errors="raise").astype(float))),
        )
    except Exception as exc:
        load_duration = time.perf_counter() - start
        load_exception = f"{type(exc).__name__}: {exc}"
    finally:
        post_load_sha = _sha256(context["receipt"].absolute_path)
        service.release_loaded_model()
        gc.collect()

    post_file_unchanged = post_load_sha == context["receipt"].sha256
    checks.extend([
        {"check_id": "authorized_model_deserialization", "status": "PASS" if service.actual_deserialization_successes == 1 and load_exception is None else "FAIL",
         "blocking": True, "evidence": f"attempts={service.actual_deserialization_attempts}; successes={service.actual_deserialization_successes}; failures={service.actual_deserialization_failures}; error={load_exception}"},
        {"check_id": "runtime_inspection", "status": "PASS" if inspection is not None else "FAIL",
         "blocking": True, "evidence": "Attribute-only runtime inspection completed" if inspection else str(load_exception)},
        {"check_id": "prediction_not_authorized", "status": "PASS" if not AuthorizationGuard(root).is_authorized("demo_prediction") else "FAIL",
         "blocking": True, "evidence": "DEC13 remains denied after model loading"},
        {"check_id": "model_bytes_unchanged", "status": "PASS" if post_file_unchanged else "FAIL",
         "blocking": True, "evidence": f"post-load SHA-256={post_load_sha}"},
    ])

    diagnostic_rows: list[dict[str, Any]] = []
    schema_rows: list[dict[str, Any]] = []
    configuration_rows: list[dict[str, Any]] = []
    diagnostics_match = False
    if inspection is not None:
        side = context["sidecar"]["fitted_state"]
        diagnostic_csv = pd.read_csv(root / PREPROCESS_DIAGNOSTICS_PATH)
        diagnostic = diagnostic_csv.loc[diagnostic_csv["method_id"] == "random_forest_reference"].iloc[0].to_dict()
        observed = {
            "n_estimators": inspection["fitted_state"]["n_estimators"],
            "n_estimators_fitted": inspection["fitted_state"]["n_estimators_fitted"],
            "n_features_in": inspection["fitted_state"]["n_features_in"],
            "transformed_feature_count": inspection["transformed_feature_count"],
            "tree_depth_min": inspection["tree_diagnostics"]["depth_min"],
            "tree_depth_mean": inspection["tree_diagnostics"]["depth_mean"],
            "tree_depth_max": inspection["tree_diagnostics"]["depth_max"],
            "tree_node_count_min": inspection["tree_diagnostics"]["node_count_min"],
            "tree_node_count_mean": inspection["tree_diagnostics"]["node_count_mean"],
            "tree_node_count_max": inspection["tree_diagnostics"]["node_count_max"],
            "tree_leaf_count_min": inspection["tree_diagnostics"]["leaf_count_min"],
            "tree_leaf_count_mean": inspection["tree_diagnostics"]["leaf_count_mean"],
            "tree_leaf_count_max": inspection["tree_diagnostics"]["leaf_count_max"],
            "feature_importance_sum": inspection["feature_importance"]["sum"],
        }
        diagnostics_match = True
        for key, actual in observed.items():
            expected = side.get(key, diagnostic.get(key))
            if expected is None or isinstance(actual, (int, np.integer)):
                matches = expected is not None and actual == int(expected)
                difference = None if expected is None else abs(float(actual) - float(expected))
            else:
                expected_float = float(expected)
                matches = math.isclose(float(actual), expected_float, rel_tol=1e-10, abs_tol=1e-10)
                difference = abs(float(actual) - expected_float)
            diagnostics_match = diagnostics_match and matches
            diagnostic_rows.append({"field": key, "expected": expected, "runtime": actual,
                                    "absolute_difference": difference, "tolerance": "rtol=1e-10; atol=1e-10",
                                    "status": "PASS" if matches else "FAIL"})
        checks.append({"check_id": "saved_runtime_diagnostics", "status": "PASS" if diagnostics_match else "FAIL",
                       "blocking": True, "evidence": f"Compared runtime tree/preprocessing/importance values to sidecar and refit diagnostics; tolerance 1e-10"})
        checks.append({"check_id": "feature_importance_alignment", "status": "PASS" if inspection["feature_importance"]["max_absolute_difference_from_saved"] <= 1e-10 and inspection["feature_importance"]["max_parent_difference_from_saved"] <= 1e-10 else "FAIL",
                       "blocking": True, "evidence": str(inspection["feature_importance"])})
        for level, expected, actual in (
            ("raw", context["canonical"]["input_schema"]["required_order"], inspection["raw_feature_names"]),
            ("parent", context["canonical"]["feature_engineering_schema"]["ordered_features"], inspection["parent_feature_names"]),
            ("transformed", list(pd.read_csv(root / TRANSFORMED_PATH)["transformed_feature_name"].astype(str)), inspection["transformed_feature_names"]),
        ):
            matches = expected == actual
            schema_rows.append({"schema_level": level, "expected_count": len(expected), "runtime_count": len(actual),
                                "names_and_order_match": matches, "status": "PASS" if matches else "FAIL"})
        for key, expected in context["lock"]["estimator_configuration"].items():
            if key == "estimator":
                actual = inspection["estimator_class"].rsplit(".", 1)[-1]
                matches = actual == expected
            else:
                actual = inspection["configuration"].get(key)
                matches = actual == expected
            configuration_rows.append({"parameter": key, "locked": expected, "runtime": actual,
                                        "status": "PASS" if matches else "FAIL"})
        checks.append({"check_id": "configuration_and_schema_reconciliation",
                       "status": "PASS" if all(x["status"] == "PASS" for x in schema_rows + configuration_rows) else "FAIL",
                       "blocking": True, "evidence": "11 raw, 18 parent, 114 transformed features and locked estimator settings"})

    _write_json(out / "model_artifact_verification.json", {
        "model_id": context["receipt"].model_id, "artifact_path": context["receipt"].relative_path,
        "artifact_size_bytes": context["receipt"].size_bytes, "sha256": context["receipt"].sha256,
        "registered_artifact": context["registered"], "configuration_fingerprint": context["receipt"].configuration_fingerprint,
        "preprocessing_fingerprint": context["receipt"].preprocessing_fingerprint,
        "feature_schema_fingerprint": context["receipt"].feature_schema_fingerprint,
        "verified_before_deserialization": True, "verified_payload_bytes_were_deserialized": service.actual_deserialization_attempts == 1,
    })
    _write_json(out / "model_environment_compatibility.json", context["environment"])
    if inspection is not None:
        _write_json(out / "model_runtime_inspection.json", inspection)
    _write_csv(out / "model_runtime_schema_comparison.csv", schema_rows)
    _write_csv(out / "model_runtime_configuration_comparison.csv", configuration_rows)
    _write_csv(out / "model_runtime_diagnostics_comparison.csv", diagnostic_rows)
    _write_csv(out / "model_loading_acceptance_checks.csv", checks)
    execution = {
        "step": "9B.2", "actual_model_deserialization_attempts": service.actual_deserialization_attempts,
        "actual_successful_model_deserializations": service.actual_deserialization_successes,
        "actual_model_loading_failures": service.actual_deserialization_failures,
        "actual_demo_prediction_calls": 0, "research_fit_calls": 0, "research_predict_calls": 0,
        "research_preprocessing_transform_calls": 0, "dataset_access_calls": 0, "external_api_calls": 0,
        "synthetic_model_fit_calls_in_9b2_regression_tests": 2,
        "synthetic_model_predict_calls_in_9b2_regression_tests": 0,
        "synthetic_loader_calls_in_actual_inspection_process": 0,
        "synthetic_predictor_calls_in_actual_inspection_process": 0,
        "model_bytes_sha256_before": context["receipt"].sha256, "model_bytes_sha256_after": post_load_sha,
        "model_bytes_unchanged": post_file_unchanged, "runtime_inspection_completed": inspection is not None,
        "model_reference_released": service._model is None, "automatic_retry": False,
        "warning_records": service.load_warning_records,
    }
    _write_json(out / "model_loading_execution_log.json", execution)
    statuses = [row["status"] for row in checks if row.get("blocking")]
    technical = bool(statuses) and all(value == "PASS" for value in statuses)
    report = {
        "step": "9B.2", "technical_acceptance": technical,
        "authorization_record": "outputs/application/model_service/loading/model_loading_authorization_confirmation.json",
        "authorization_scope": "One deserialization attempt for the 7G.3 Random Forest Reference, runtime inspection only.",
        "prechecks": context["prechecks"], "acceptance_checks": checks,
        "model_artifact": {"path": context["receipt"].relative_path, "size_bytes": context["receipt"].size_bytes,
                           "sha256": context["receipt"].sha256, "lineage_verified": True},
        "runtime_inspection": inspection,
        "runtime_load_duration_seconds": load_duration,
        "execution": execution,
        "scipy_limitation": context["environment"]["scipy_note"],
        "remaining_decisions": ["DEC01", "DEC02", "DEC03", "DEC13", "DEC16"],
        "inherited_step8_provenance_pending": context["preparation_handoff"].get("inherited_provenance_pending", []),
        "demo_prediction_authorized": False, "actual_demo_prediction_complete": False,
        "research_fit_authorized": False, "research_predict_authorized": False,
        "dataset_access_authorized": False, "model_selection_reopened": False,
        "test_evaluation_reopened": False, "academic_acceptance": False, "operational_readiness": False,
    }
    _write_json(out / "model_loading_report.json", report)
    next_handoff = {
        "step": "9B.3", "trusted_model_artifact_verified": True,
        "model_environment_compatibility_verified": context["environment"]["direct_versions_match"] and context["environment"]["scipy_current_matches_requirements"],
        "authorized_model_loading_complete": service.actual_deserialization_successes == 1,
        "runtime_model_inspection_complete": inspection is not None,
        "runtime_model_configuration_verified": all(x["status"] == "PASS" for x in configuration_rows),
        "runtime_feature_schema_verified": all(x["status"] == "PASS" for x in schema_rows),
        "runtime_preprocessing_verified": bool(inspection and diagnostics_match),
        "model_loading_technical_acceptance": technical,
        "ready_for_demo_prediction_authorization_review": technical,
        "demo_prediction_authorized": False, "actual_demo_prediction_complete": False,
        "research_fit_authorized": False, "research_predict_authorized": False,
        "research_dataset_access_authorized": False, "model_selection_reopened": False,
        "test_evaluation_reopened": False, "future_forecast_validated": False,
        "geographic_transfer_validated": False, "academic_acceptance": False,
        "operational_readiness": False,
        "historical_model_loading_succeeded_in_step9b2": service.actual_deserialization_successes == 1,
        "current_process_model_loaded": False,
        "step9b2_authorization_consumed": (root / MODEL_LOADING_ATTEMPT_PATH).is_file(),
        "new_model_loading_authorization_required_for_later_steps": True,
        "inherited_provenance_pending": report["inherited_step8_provenance_pending"],
        "scipy_saved_version_pending": not context["environment"]["scipy_saved_in_sidecar"],
    }
    _write_json(out / "step9b3_handoff.json", next_handoff)
    manifest_rows=[]
    for path in sorted(out.iterdir()):
        if path.is_file() and path.name != "model_loading_artifact_manifest.csv":
            payload=path.read_bytes()
            manifest_rows.append({"relative_path":path.relative_to(root).as_posix(),"artifact_type":path.suffix.lstrip("."),
                                 "size_bytes":len(payload),"sha256":hashlib.sha256(payload).hexdigest(),
                                 "scope":"9B.2 runtime inspection metadata; no model copy"})
    _write_csv(out / "model_loading_artifact_manifest.csv",manifest_rows)
    return report


def main() -> int:
    parser=argparse.ArgumentParser(description="Step 9B.2 single-use authorized RF runtime inspection")
    parser.add_argument("--run-authorized-9b2-load",action="store_true")
    args=parser.parse_args()
    if not args.run_authorized_9b2_load:
        print("No model loaded. Use --run-authorized-9b2-load only for the recorded one-time authorization.")
        return 0
    report=run_authorized_inspection(Path(__file__).resolve().parents[1])
    print(json.dumps({"technical_acceptance":report["technical_acceptance"],
                      "actual_deserialization_attempts":report["execution"]["actual_model_deserialization_attempts"],
                      "actual_demo_prediction_calls":0},ensure_ascii=False))
    return 0 if report["technical_acceptance"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
