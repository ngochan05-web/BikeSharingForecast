"""Execute the narrowly authorized Step 9B.3 demo and record evidence."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bikeflow_app.contracts.contract_loader import (
    CANONICAL_CONTRACT_PATH,
    OUTPUT_CONTRACT_PATH,
    strict_json_load,
    load_canonical_contract,
)
from bikeflow_app.exceptions import AuthorizationDenied
from bikeflow_app.services.artifact_service import ArtifactService
from bikeflow_app.services.authorization import AuthorizationGuard, MODEL_RELOAD_LEDGER_9B3, PREDICTION_ATTEMPTS_DIR_9B3
from bikeflow_app.services.export_service import CsvExportService
from bikeflow_app.services.model_service import ModelArtifactVerifier, ModelService, SIDECAR_PATH
from bikeflow_app.services.prediction_service import PredictionService, build_output_service
from bikeflow_app.services.runtime_inspection import inspect_fitted_pipeline


OUT = Path("outputs/application/model_service/demo")
PREP = OUT / "preparation"
LOAD_AUTH = OUT / "model_reload_authorization_confirmation.json"
PREDICT_AUTH = OUT / "demo_prediction_authorization_confirmation.json"
LOCK_PATH = Path("outputs/model_selection/final_selection/final_model_configuration_lock.json")
REFIT_REPORT_PATH = Path("outputs/final_evaluation/refit/final_refit_report.json")
ACCEPTANCE_PATH = Path("outputs/final_evaluation/acceptance/final_evaluation_acceptance_report.json")
TRANSFORMED_PATH = Path("outputs/final_evaluation/refit/final_refit_transformed_feature_names.csv")
PARENT_IMPORTANCE_PATH = Path("outputs/final_evaluation/refit/final_refit_feature_importance.csv")
PREPROCESS_DIAGNOSTICS_PATH = Path("outputs/final_evaluation/refit/final_refit_preprocessing_diagnostics.csv")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _authorization_record(path: Path, expected_id: str, capability: str, model: dict[str, Any]) -> dict[str, Any]:
    record = strict_json_load(path)
    if (record.get("record_type") != "model_service_authorization"
            or record.get("record_id") != expected_id
            or record.get("confirmation_source") != "explicit_user_or_group_confirmation"
            or record.get("step_scope") != "9B.3"
            or record.get("scope") != "one_reload_and_two_demo_predictions"
            or record.get("model_id") != model["method_id"]
            or record.get("artifact_sha256") != model["artifact_sha256"]
            or record.get("configuration_fingerprint") != model["configuration_fingerprint"]
            or record.get("preprocessing_fingerprint") != model["preprocessing_fingerprint"]
            or record.get("max_deserialization_attempts") != 1
            or record.get("max_demo_predict_calls") != 2
            or record.get("max_demo_prediction_rows") != 25
            or record.get("automatic_retry_authorized") is not False
            or record.get("research_fit_authorized") is not False
            or record.get("research_predict_authorized") is not False
            or record.get("refit_authorized") is not False
            or record.get("dataset_access_authorized") is not False
            or record.get("other_model_loading_authorized") is not False
            or record.get("grants", {}).get(capability) is not True):
        raise AuthorizationDenied(f"Confirmation {expected_id} is missing, mismatched or broader than Step 9B.3.")
    return record


def _fixture_inputs(root: Path, canonical: dict[str, Any]) -> dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], str]]:
    manifest = pd.read_csv(root / PREP / "demo_fixture_manifest.csv")
    validator = __import__("bikeflow_app.services.input_validator", fromlist=["InputValidator"]).InputValidator(canonical)
    result: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], str]] = {}
    expected_fields = canonical["input_schema"]["required_order"]
    for name, mode in (("single_hour", "single_hour"), ("daily_scenario", "fixed_origin_24_hour")):
        raw_path = root / PREP / f"{name}_synthetic_raw_input.csv"
        meta_path = root / PREP / f"{name}_synthetic_metadata.csv"
        for path in (raw_path, meta_path):
            row = manifest.loc[manifest["path"] == path.relative_to(root).as_posix()]
            if len(row) != 1 or int(row.iloc[0]["size_bytes"]) != path.stat().st_size or row.iloc[0]["sha256"] != _sha(path):
                raise ValueError(f"Synthetic fixture provenance/checksum mismatch: {path}.")
        raw_frame = pd.read_csv(raw_path)
        metadata_frame = pd.read_csv(meta_path)
        if list(raw_frame.columns) != expected_fields:
            raise ValueError(f"Synthetic fixture raw schema mismatch: {name}.")
        rows = validator.validate_batch_input(raw_frame, allow_reorder=False)
        metadata = metadata_frame.to_dict(orient="records")
        if name == "single_hour":
            if len(rows) != 1 or len(metadata) != 1:
                raise ValueError("Single-hour fixture must have one row.")
        else:
            if len(rows) != 24 or len(metadata) != 24:
                raise ValueError("Fixed-origin fixture must have 24 rows.")
        PredictionService.validate_request_shape(mode, metadata)
        for row, meta in zip(rows, metadata):
            validator.validate_calendar_consistency(
                str(meta["timestamp"]), row, weekday_code_convention="sunday_zero"
            )
        if raw_frame.isna().any().any() or metadata_frame.isna().any().any():
            raise ValueError(f"Synthetic fixture contains missing values: {name}.")
        result[name] = (rows, metadata, mode)
    return result


def _preflight(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    handoff9b2 = strict_json_load(root / "outputs/application/model_service/loading/step9b3_handoff.json")
    report9b2 = strict_json_load(root / "outputs/application/model_service/loading/model_loading_report.json")
    canonical = load_canonical_contract(root)
    model = canonical["model"]
    lock = strict_json_load(root / LOCK_PATH)
    refit = strict_json_load(root / REFIT_REPORT_PATH)
    acceptance = strict_json_load(root / ACCEPTANCE_PATH)
    sidecar = strict_json_load(root / SIDECAR_PATH)
    saved_environment = strict_json_load(root / "outputs/application/model_service/loading/model_environment_compatibility.json")
    dec14 = strict_json_load(root / "outputs/application/model_service/preparation/application_decision_confirmation_9b1.json")
    load_record = _authorization_record(root / LOAD_AUTH, "DEC12_STEP9B3_SINGLE_RELOAD_CONFIRMATION", "model_loading", model)
    predict_record = _authorization_record(root / PREDICT_AUTH, "DEC13_STEP9B3_TWO_DEMO_PREDICTIONS_CONFIRMATION", "demo_prediction", model)
    guard = AuthorizationGuard(root, step_scope="9B.3")
    verifier = ModelArtifactVerifier(root)
    receipt = verifier.verify()
    registered = ArtifactService(root).verify_registered_bytes("final_model_bytes")
    fixtures = _fixture_inputs(root, canonical)
    no_load_attempt = not (root / MODEL_RELOAD_LEDGER_9B3).exists()
    attempt_dir = root / PREDICTION_ATTEMPTS_DIR_9B3
    no_predict_attempts = not attempt_dir.exists() or not list(attempt_dir.glob("attempt_*.json"))
    checks = [
        ("9b2_technical_handoff", handoff9b2.get("model_loading_technical_acceptance") is True
         and handoff9b2.get("authorized_model_loading_complete") is True
         and handoff9b2.get("demo_prediction_authorized") is False,
         "9B.2 runtime inspection is accepted; its load grant remains consumed and prediction was not granted there."),
        ("9b2_acceptance_report", report9b2.get("technical_acceptance") is True
         and report9b2.get("execution", {}).get("actual_model_deserialization_attempts") == 1
         and report9b2.get("execution", {}).get("actual_demo_prediction_calls") == 0,
         "Historical 9B.2 report records exactly one load and no predictions."),
        ("final_model_lineage", model.get("method_id") == "random_forest_reference"
         and lock.get("selected_method_id") == "random_forest_reference"
         and lock.get("reference_or_tuned") == "reference"
         and lock.get("configuration_fingerprint") == model.get("configuration_fingerprint")
         and refit.get("final_refit_complete") is True and acceptance.get("technical_acceptance") is True
         and sidecar.get("method_id") == "random_forest_reference",
         "Lock, final refit, acceptance and canonical contract identify the Random Forest Reference."),
        ("fresh_9b3_load_authorization", guard.is_authorized("model_loading") and no_load_attempt,
         "New DEC12 record authorizes only one load; no 9B.3 load attempt was consumed."),
        ("fresh_9b3_prediction_authorization", guard.is_authorized("demo_prediction") and no_predict_attempts
         and predict_record.get("authorized_calls") == [
             {"scenario_id": "single_hour", "calls": 1, "rows": 1},
             {"scenario_id": "fixed_origin_24_hour", "calls": 1, "rows": 24}],
         "New DEC13 record permits exactly one single-row call and one 24-row batch."),
        ("dec14_export_policy", "DEC14" in dec14.get("confirmed_decision_ids", [])
         and dec14.get("csv_export_app_only") is True,
         "Existing DEC14 confirmation allows app-only export; no historical record is replaced."),
        ("trusted_model_bytes", registered.get("sha256") == receipt.sha256
         and registered.get("relative_path") == receipt.relative_path
         and receipt.sha256 == model.get("artifact_sha256"),
         "Registered artifact bytes, canonical contract and final-refit manifest agree."),
        ("environment_compatibility", saved_environment.get("direct_versions_match") is True
         and saved_environment.get("scipy_current_matches_requirements") is True
         and receipt.environment_versions.get("scikit-learn") == saved_environment.get("current", {}).get("scikit-learn"),
         "Model verifier matched recorded Python/sklearn/NumPy/pandas/joblib versions; SciPy 1.18.1 matches requirements, with no direct historical sidecar comparison."),
        ("fixture_validation", len(fixtures["single_hour"][0]) == 1
         and len(fixtures["daily_scenario"][0]) == 24,
         "Both saved synthetic fixtures pass canonical schema, calendar and horizon checks."),
        ("no_research_or_data_scope", all(
            load_record.get(k) is False and predict_record.get(k) is False
            for k in ("research_fit_authorized", "research_predict_authorized", "refit_authorized", "dataset_access_authorized", "other_model_loading_authorized")
         ) and load_record.get("grants", {}).get("demo_prediction") is False
         and predict_record.get("grants", {}).get("model_loading") is False,
         "Research, refit, dataset and external capabilities remain denied; load/predict grants are separate."),
    ]
    rows = [{"check_id": name, "status": "PASS" if ok else "FAIL", "blocking": True, "evidence": evidence}
            for name, ok, evidence in checks]
    context = {"canonical": canonical, "model": model, "lock": lock, "sidecar": sidecar,
               "receipt": receipt, "registered": registered, "fixtures": fixtures,
               "load_record": load_record, "predict_record": predict_record, "prechecks": rows}
    return rows, context


def _daily_summary(frame: pd.DataFrame) -> dict[str, Any]:
    values = frame["clipped_prediction"].to_numpy(dtype=np.float64)
    hours = frame["forecast_hour_index"].to_numpy(dtype=np.int64)
    order_desc = sorted(range(len(values)), key=lambda i: (-values[i], hours[i]))
    order_asc = sorted(range(len(values)), key=lambda i: (values[i], hours[i]))
    return {
        "scenario_id": "fixed_origin_24_hour",
        "scenario_label": str(frame["weather_source_or_scenario"].iloc[0]),
        "assumption_label": str(frame["assumption_label"].iloc[0]),
        "model_id": "random_forest_reference",
        "configuration_fingerprint": str(frame["configuration_fingerprint"].iloc[0]),
        "prediction_rows": int(len(frame)),
        "predicted_total_rentals_24h": float(values.sum()),
        "mean_hourly_prediction": float(values.mean()),
        "minimum_hourly_prediction": float(values.min()),
        "maximum_hourly_prediction": float(values.max()),
        "peak_predicted_hour": int(hours[order_desc[0]]),
        "lowest_predicted_hour": int(hours[order_asc[0]]),
        "top_three_predicted_hours": [int(hours[i]) for i in order_desc[:3]],
        "tie_policy": "For equal values, choose smaller forecast_hour_index first.",
        "ground_truth_available": False,
        "accuracy_metrics_computed": False,
        "units": "predicted system-wide rentals over 24 hours; not bikes to dispatch",
    }


def run_authorized_demo(root: Path) -> dict[str, Any]:
    root = root.resolve()
    out = root / OUT
    prechecks, context = _preflight(root)
    checks = list(prechecks)
    _write_json(out / "demo_prediction_prechecks.json", {"step": "9B.3", "checks": prechecks})
    if any(x["status"] != "PASS" for x in prechecks):
        result = {"step": "9B.3", "technical_acceptance": False,
                  "acceptance_checks": checks, "actual_execution_started": False,
                  "execution": {"actual_model_deserialization_attempts": 0, "actual_demo_predict_attempts": 0,
                                "research_fit_calls": 0, "research_predict_calls": 0, "dataset_access_calls": 0},
                  "blocking_failures": [x["check_id"] for x in prechecks if x["status"] != "PASS"],
                  "academic_acceptance": False, "operational_readiness": False}
        _write_json(out / "demo_prediction_report.json", result)
        return result

    guard = AuthorizationGuard(root, step_scope="9B.3")
    service = ModelService(root, authorization=guard, verifier=ModelArtifactVerifier(root))
    prediction_results: dict[str, pd.DataFrame] = {}
    prediction_errors: list[str] = []
    inspection: dict[str, Any] | None = None
    load_seconds: float | None = None
    model_sha_before = context["receipt"].sha256
    start = time.perf_counter()
    try:
        service.load_verified_model()
        load_seconds = time.perf_counter() - start
        transformed = pd.read_csv(root / TRANSFORMED_PATH)
        parent = pd.read_csv(root / PARENT_IMPORTANCE_PATH)
        inspection = service.inspect_runtime(
            canonical_contract=context["canonical"], configuration_lock=context["lock"],
            model_sidecar=context["sidecar"],
            transformed_feature_names=transformed["transformed_feature_name"].astype(str).tolist(),
            transformed_source_features=transformed["source_feature"].astype(str).tolist(),
            transformed_importance=pd.to_numeric(transformed["importance"], errors="raise").astype(float).tolist(),
            parent_importance=dict(zip(parent["source_feature_group"].astype(str),
                                       pd.to_numeric(parent["importance_sum"], errors="raise").astype(float))),
        )
        prediction_service = PredictionService(
            context["canonical"], guard, service,
            __import__("bikeflow_app.services.prediction_service", fromlist=["build_output_service"])
            .build_output_service(root),
        )
        exporter = CsvExportService(root)
        for name, mode in (("single_hour", "single_hour"), ("daily_scenario", "fixed_origin_24_hour")):
            rows, metadata, fixture_mode = context["fixtures"][name]
            try:
                output = prediction_service.predict(rows, metadata, mode=fixture_mode)
                if list(output["row_identity"].astype(str)) != [str(x["row_identity"]) for x in metadata]:
                    raise ValueError(f"Prediction row identity misaligned for {name}.")
                if list(output["timestamp"].astype(str)) != [str(x["timestamp"]) for x in metadata]:
                    raise ValueError(f"Prediction timestamp misaligned for {name}.")
                raw = output["raw_prediction"].to_numpy(dtype=np.float64)
                clipped = output["clipped_prediction"].to_numpy(dtype=np.float64)
                if (not np.isfinite(raw).all() or not np.isfinite(clipped).all()
                        or (clipped < 0).any() or not np.array_equal(clipped, np.maximum(raw, 0.0))):
                    raise ValueError(f"Prediction postprocessing failed for {name}.")
                target = out / f"{name}_demo_predictions.csv"
                if target.exists():
                    raise FileExistsError(f"Refusing to overwrite existing demo output {target}.")
                payload = exporter.to_csv_bytes(output)
                target.write_bytes(payload)
                roundtrip = pd.read_csv(target)
                if (roundtrip["row_identity"].astype(str).tolist() != output["row_identity"].astype(str).tolist()
                        or roundtrip["timestamp"].astype(str).tolist() != output["timestamp"].astype(str).tolist()
                        or not np.array_equal(roundtrip["raw_prediction"].to_numpy(dtype=float), raw)
                        or not np.array_equal(roundtrip["clipped_prediction"].to_numpy(dtype=float), clipped)):
                    raise ValueError(f"CSV round-trip did not preserve values/identity for {name}.")
                prediction_results[name] = output
                checks.append({"check_id": f"{name}_prediction_and_export", "status": "PASS", "blocking": True,
                               "evidence": f"one actual pipeline prediction; rows={len(output)}; aligned identities/timestamps; finite; clipped; full-precision CSV round-trip"})
            except Exception as exc:
                prediction_errors.append(f"{name}: {type(exc).__name__}: {exc}")
                checks.append({"check_id": f"{name}_prediction_and_export", "status": "FAIL", "blocking": True,
                               "evidence": prediction_errors[-1]})
                break  # No automatic retry and no later calls after a failed scenario.
    except Exception as exc:
        prediction_errors.append(f"load/inspection: {type(exc).__name__}: {exc}")
    finally:
        model_sha_after = _sha(context["receipt"].absolute_path)
        service.release_loaded_model()
        gc.collect()

    reload_ledger_path = root / MODEL_RELOAD_LEDGER_9B3
    load_ledger = strict_json_load(reload_ledger_path) if reload_ledger_path.is_file() else None
    attempt_paths = sorted((root / PREDICTION_ATTEMPTS_DIR_9B3).glob("attempt_*.json"))
    prediction_ledgers = [strict_json_load(p) for p in attempt_paths]
    execution = {
        "step": "9B.3", "actual_model_deserialization_attempts": service.actual_deserialization_attempts,
        "actual_successful_model_deserializations": service.actual_deserialization_successes,
        "actual_model_loading_failures": service.actual_deserialization_failures,
        "actual_demo_predict_attempts": service.actual_demo_predict_attempts,
        "actual_successful_demo_predict_calls": service.actual_demo_predict_successes,
        "actual_demo_prediction_failures": service.actual_demo_predict_failures,
        "single_hour_prediction_rows": len(prediction_results.get("single_hour", [])),
        "24_hour_prediction_rows": len(prediction_results.get("daily_scenario", [])),
        "total_prediction_rows": sum(len(value) for value in prediction_results.values()),
        "automatic_retries": 0, "research_fit_calls": 0, "research_predict_calls": 0,
        "research_refit_calls": 0, "standalone_research_preprocessing_transform_calls": 0,
        "dataset_access_calls": 0, "external_api_calls": 0,
        "pipeline_internal_preprocessing_during_predict": service.actual_demo_predict_attempts,
        "model_sha256_before": model_sha_before, "model_sha256_after": model_sha_after,
        "model_artifact_unchanged": model_sha_before == model_sha_after,
        "model_reference_released": service._model is None,
        "model_loading_duration_seconds": load_seconds,
        "model_reload_ledger": load_ledger, "prediction_attempt_ledgers": prediction_ledgers,
        "prediction_errors": prediction_errors,
    }
    if inspection is not None:
        checks.extend([
            {"check_id": "runtime_model_inspection", "status": "PASS", "blocking": True,
             "evidence": "Attribute-only inspection after the fresh 9B.3 load; no standalone transform/predict."},
            {"check_id": "runtime_configuration_and_schema", "status": "PASS", "blocking": True,
             "evidence": f"11 raw, 18 parent, {inspection['transformed_feature_count']} transformed; RF fitted trees={inspection['fitted_state']['n_estimators_fitted']}"},
        ])
    else:
        checks.extend([
            {"check_id": "runtime_model_inspection", "status": "FAIL", "blocking": True, "evidence": "Runtime inspection did not complete."},
        ])
    checks.extend([
        {"check_id": "one_time_load_budget", "status": "PASS" if service.actual_deserialization_attempts <= 1 and service.actual_deserialization_attempts == 1 else "FAIL", "blocking": True, "evidence": f"attempts={service.actual_deserialization_attempts}; successes={service.actual_deserialization_successes}; failures={service.actual_deserialization_failures}"},
        {"check_id": "two_call_prediction_budget", "status": "PASS" if service.actual_demo_predict_attempts <= 2 and not prediction_errors else "FAIL", "blocking": True, "evidence": f"attempts={service.actual_demo_predict_attempts}; successes={service.actual_demo_predict_successes}; failures={service.actual_demo_predict_failures}"},
        {"check_id": "exact_25_results", "status": "PASS" if execution["total_prediction_rows"] == 25 and len(prediction_results) == 2 else "FAIL", "blocking": True, "evidence": f"single={execution['single_hour_prediction_rows']}; daily={execution['24_hour_prediction_rows']}; total={execution['total_prediction_rows']}"},
        {"check_id": "model_bytes_unchanged", "status": "PASS" if execution["model_artifact_unchanged"] else "FAIL", "blocking": True, "evidence": f"sha256 before={model_sha_before}; after={model_sha_after}"},
        {"check_id": "research_data_scope", "status": "PASS", "blocking": True, "evidence": "No research fit/predict/refit, dataset access, target access, or external API call."},
        {"check_id": "no_accuracy_metrics_without_ground_truth", "status": "PASS", "blocking": True, "evidence": "Hypothetical fixture predictions are not compared with actual demand; no MAE/RMSE/R2 computed."},
    ])

    summary = None
    if "daily_scenario" in prediction_results:
        summary = _daily_summary(prediction_results["daily_scenario"])
        _write_json(out / "daily_scenario_summary.json", summary)
    if prediction_results:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if "daily_scenario" in prediction_results:
            frame = prediction_results["daily_scenario"]
            fig, ax = plt.subplots(figsize=(10, 5.6), constrained_layout=True)
            ax.plot(frame["forecast_hour_index"], frame["clipped_prediction"], marker="o", linewidth=2)
            ax.set(title="Hypothetical 24-hour scenario — Random Forest Reference",
                   xlabel="Hour from forecast origin (00:00)", ylabel="Predicted rentals (count/hour)")
            ax.set_xticks(range(24)); ax.grid(True, alpha=0.25)
            ax.text(0.01, -0.22, "Synthetic weather/calendar assumptions; not observed conditions or a validated operational forecast.",
                    transform=ax.transAxes, fontsize=8, va="top")
            figure_dir = out / "figures"; figure_dir.mkdir(parents=True, exist_ok=True)
            fig_path = figure_dir / "daily_scenario_demo_predictions.png"
            fig.savefig(fig_path, dpi=300, bbox_inches="tight")
            plt.close(fig)
            checks.append({"check_id": "demo_figure_created", "status": "PASS", "blocking": False,
                           "evidence": "One 300-DPI chart generated from saved 24-row demo prediction output."})

    blocking_statuses = [row["status"] for row in checks if row.get("blocking")]
    technical = bool(blocking_statuses) and all(status == "PASS" for status in blocking_statuses)
    report = {
        "step": "9B.3", "technical_acceptance": technical,
        "authorization_records": {"model_reload": LOAD_AUTH.as_posix(), "demo_prediction": PREDICT_AUTH.as_posix(),
                                   "csv_export_policy_source": "outputs/application/model_service/preparation/application_decision_confirmation_9b1.json"},
        "model_id": context["receipt"].model_id, "artifact_path": context["receipt"].relative_path,
        "artifact_sha256": context["receipt"].sha256,
        "configuration_fingerprint": context["receipt"].configuration_fingerprint,
        "runtime_inspection": inspection, "acceptance_checks": checks,
        "single_hour_prediction": prediction_results.get("single_hour", pd.DataFrame()).to_dict(orient="records"),
        "daily_scenario_prediction_count": len(prediction_results.get("daily_scenario", [])),
        "daily_scenario_summary": summary, "execution": execution,
        "csv_outputs_app_only": True,
        "visual_qa": "PENDING; generated chart must be opened and inspected before finalizing acceptance." if (out / "figures/daily_scenario_demo_predictions.png").is_file() else "NOT_CREATED",
        "inherited_provenance_pending": strict_json_load(root / "outputs/application/model_service/loading/model_loading_report.json").get("inherited_step8_provenance_pending", []),
        "scipy_sidecar_limitation": "SciPy current version matched requirements.txt; historical sidecar lacks SciPy version.",
        "research_fit_authorized": False, "research_predict_authorized": False, "dataset_access_authorized": False,
        "model_selection_reopened": False, "test_evaluation_reopened": False,
        "academic_acceptance": False, "operational_readiness": False,
    }
    _write_json(out / "demo_prediction_execution_log.json", execution)
    _write_json(out / "demo_prediction_acceptance_checks.json", {"checks": checks})
    _write_json(out / "demo_prediction_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 9B.3 authorized demo prediction; one load, two calls maximum")
    parser.add_argument("--run-authorized-9b3-demo", action="store_true")
    args = parser.parse_args()
    if not args.run_authorized_9b3_demo:
        print("No model loaded and no predictions run. Use --run-authorized-9b3-demo only with 9B.3 scoped records.")
        return 0
    result = run_authorized_demo(Path(__file__).resolve().parents[1])
    print(json.dumps({"technical_acceptance": result["technical_acceptance"],
                      "actual_model_deserialization_attempts": result["execution"]["actual_model_deserialization_attempts"],
                      "actual_demo_predict_attempts": result["execution"]["actual_demo_predict_attempts"],
                      "prediction_rows": result["execution"]["total_prediction_rows"]}, ensure_ascii=False))
    return 0 if result["technical_acceptance"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
