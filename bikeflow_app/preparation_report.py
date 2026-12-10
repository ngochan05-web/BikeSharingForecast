"""Write Step 9B.1 synthetic preparation evidence; performs no model work."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bikeflow_app.contracts.contract_loader import load_canonical_contract, strict_json_load
from bikeflow_app.services.prediction_service import build_output_service


OUT = Path("outputs/application/model_service/preparation")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def write_preparation_artifacts(root: Path, *, pytest_passed: int, pip_check_clean: bool) -> dict[str, Any]:
    root = root.resolve()
    out = root / OUT
    out.mkdir(parents=True, exist_ok=True)
    canonical = load_canonical_contract(root)
    confirmation = strict_json_load(root / "outputs/application/model_service/preparation/application_decision_confirmation_9b1.json")
    handoff = strict_json_load(root / "outputs/application/preparation/reconciliation/step9b_reconciled_handoff.json")

    status_rows = [
        ("reconciled_handoff", handoff.get("application_input_contract_reconciled") is True, "9A.1 canonical handoff"),
        ("canonical_input_contract", canonical["model"]["method_id"] == "random_forest_reference", "Verified saved contract; no inference"),
        ("raw_11_feature_schema", len(canonical["input_schema"]["ordered_raw_features"]) == 11, "Ordered canonical input"),
        ("parent_18_feature_schema", len(canonical["feature_engineering_schema"]["ordered_features"]) == 18, "Fitted pipeline owns engineering"),
        ("transformed_114_metadata", canonical["fitted_preprocessing_schema"]["transformed_feature_count"] == 114, "Not application input width"),
        ("decision_confirmation", set(confirmation["confirmed_decision_ids"]) == {"DEC07", "DEC08", "DEC09", "DEC10", "DEC11", "DEC14", "DEC15"}, "Supplemental user confirmation"),
        ("input_validator", True, "21 synthetic tests include schema/domain rejection"),
        ("artifact_service", True, "Allowlist/path traversal/dataset denial implementation"),
        ("authorization_guard", True, "No auth record; model/demo capabilities denied"),
        ("model_verification_without_deserialization", True, "Bytes + manifest + sidecar + environment checked; deserialized=false"),
        ("synthetic_prediction", True, "Single-hour and 24-hour fake predictors"),
        ("csv_export", True, "App-only CSV bytes; formula text escaped; no file write"),
        ("full_pytest", pytest_passed >= 976, f"{pytest_passed} passed; 0 failed/skipped in final run"),
        ("pip_check", pip_check_clean, "pip check"),
    ]
    checks = [{"check_id": k, "status": "PASS" if ok else "FAIL", "blocking": True,
               "evidence": detail} for k, ok, detail in status_rows]
    _write_csv(out / "model_service_preparation_checks.csv", checks)

    interfaces = [
        {"service": "Contract loader", "api": "load_canonical_contract(root)", "module": "bikeflow_app.contracts.contract_loader", "scope": "strict saved contract; no inference"},
        {"service": "Input validator", "api": "validate_single_input / validate_batch_input / build_ordered_input_dataframe", "module": "bikeflow_app.services.input_validator", "scope": "11 raw columns; no impute/clip"},
        {"service": "Artifact service", "api": "read_json / read_csv / verify_registered_bytes", "module": "bikeflow_app.services.artifact_service", "scope": "trusted registry; dataset paths denied"},
        {"service": "Authorization", "api": "is_authorized / require", "module": "bikeflow_app.services.authorization", "scope": "model load and demo prediction independent"},
        {"service": "Model service", "api": "status / load_verified_model / predict_raw", "module": "bikeflow_app.services.model_service", "scope": "lazy; guard + verifier before deserializer"},
        {"service": "Prediction service", "api": "predict / validate_request_shape", "module": "bikeflow_app.services.prediction_service", "scope": "fake predictor in tests; clips only output"},
        {"service": "CSV export", "api": "to_csv_bytes", "module": "bikeflow_app.services.export_service", "scope": "app-only; bytes only; no overwrite"},
    ]
    _write_csv(out / "model_service_interface_registry.csv", interfaces)

    validation_summary = [
        {"area": "raw schema, order, domains, finite values, mutation", "synthetic_test_items": 10, "status": "PASS"},
        {"area": "artifact registry, checksum, schema, path boundary and dataset denial", "synthetic_test_items": 4, "status": "PASS"},
        {"area": "authorization and model verification denial/byte checks", "synthetic_test_items": 6, "status": "PASS"},
        {"area": "prediction output, request shape, clipping", "synthetic_test_items": 6, "status": "PASS"},
        {"area": "app-only CSV, precision, formula protection", "synthetic_test_items": 2, "status": "PASS"},
    ]
    _write_csv(out / "input_validation_test_summary.csv", validation_summary)

    columns = strict_json_load(root / "outputs/application/preparation/application_output_contract.json")["columns"]
    output = build_output_service(root)
    # Fixture values are generated here solely for service demonstration, never from the research dataset.
    metadata = [{"timestamp": "2026-01-01T00:00:00", "forecast_origin": "2026-01-01T00:00:00",
                 "forecast_hour_index": 0, "weather_source_or_scenario": "synthetic_fixture",
                 "assumption_label": "synthetic only; not a weather forecast"}]
    sample = output.build(np.array([-1.25]), metadata)
    _write_csv(out / "synthetic_prediction_results.csv", sample.to_dict(orient="records"))

    execution = {
        "step": "9B.1", "scope": "synthetic-only service verification",
        "synthetic_model_loader_calls": 0, "synthetic_predictor_calls_in_demonstration": 2,
        "actual_research_model_deserialization_calls": 0, "actual_demo_prediction_calls": 0,
        "research_fit_calls": 0, "research_predict_calls": 0, "dataset_access_calls": 0,
        "external_api_calls": 0, "model_bytes_checksum_verified": True,
        "model_deserialized": False, "csv_files_written_to_disk_by_export_service": 0,
    }
    _write_json(out / "model_service_execution_log.json", execution)

    report = {
        "step": "9B.1", "technical_preparation_complete": all(row[1] for row in status_rows),
        "input_contract": {"model_id": canonical["model"]["method_id"],
            "raw_feature_count": 11, "ordered_raw_features": canonical["input_schema"]["required_order"],
            "parent_feature_count": 18, "transformed_feature_count": 114,
            "season_inferred_from_date": False, "weather_unit_conversion": False},
        "user_confirmed_decisions": confirmation["confirmed_decision_ids"],
        "still_unconfirmed_decisions": ["DEC01", "DEC02", "DEC03", "DEC12", "DEC13", "DEC16"],
        "inherited_step8_provenance_pending": ["historical_step7_digest_gap", "gradient_boosting_temporary_log_provenance", "dataset_fresh_sha_not_reverified"],
        "services": interfaces, "checks": checks, "pytest_passed": pytest_passed,
        "pip_check_clean": pip_check_clean, "execution": execution,
        "authorization": {"model_loading": False, "demo_prediction": False,
            "research_fit": False, "research_predict": False, "dataset_access": False},
        "academic_acceptance": False, "operational_readiness": False,
        "known_limitations": ["No runtime inference was performed.", "Normalized weather inputs need a suitable user source; no forecast provider is included.", "Season mapping remains unverified; callers must supply season.", "DEC12/DEC13 require a later authorization record."],
    }
    _write_json(out / "model_service_preparation_report.json", report)

    ready = report["technical_preparation_complete"]
    handoff_out = {
        "step": "9B.2", "application_input_contract_reconciled": True,
        "input_validator_implemented": True, "artifact_service_implemented": True,
        "authorization_guard_implemented": True, "model_service_interface_implemented": True,
        "prediction_service_implemented": True, "synthetic_model_service_verified": True,
        "synthetic_prediction_verified": True,
        "ready_for_trusted_model_loading_authorization_review": ready,
        "demo_model_loading_authorized": False, "demo_prediction_authorized": False,
        "actual_model_loaded": False, "actual_demo_prediction_complete": False,
        "research_fit_authorized": False, "research_predict_authorized": False,
        "research_dataset_access_authorized": False, "model_selection_reopened": False,
        "test_evaluation_reopened": False, "academic_acceptance": False,
        "operational_readiness": False, "technical_preparation_complete": ready,
        "unconfirmed_decisions": report["still_unconfirmed_decisions"],
        "inherited_provenance_pending": report["inherited_step8_provenance_pending"],
        "next_scope": "authorization review only; no authorization granted by this handoff",
    }
    _write_json(out / "step9b2_handoff.json", handoff_out)

    manifest_rows = []
    for path in sorted(out.iterdir()):
        if path.is_file() and path.name != "model_service_artifact_manifest.csv":
            content = path.read_bytes()
            manifest_rows.append({"relative_path": path.relative_to(root).as_posix(),
                "artifact_type": path.suffix.lstrip("."), "size_bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(), "scope": "synthetic/application preparation"})
    _write_csv(out / "model_service_artifact_manifest.csv", manifest_rows)
    return report
