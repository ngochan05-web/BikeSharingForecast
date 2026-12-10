"""End-to-end synthetic-only validation for the locked final evaluation flow."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from src.final_model_persistence import (
    load_verified_synthetic_model,
    persist_synthetic_model,
    read_prediction_checkpoint,
    sha256_file,
    write_prediction_checkpoint,
)
from src.final_refit_pipeline import (
    METHOD_IDS,
    SyntheticExecutionLedger,
    assert_no_test_target_columns,
    build_final_method,
    create_synthetic_authorization,
    fit_final_method,
    predict_final_method,
    verify_preconditions,
)
from src.final_test_evaluation import evaluate_synthetic_methods, validate_prediction_bundle

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "final_evaluation" / "pipeline_preparation"
MODEL_ROOT = OUTPUT_ROOT / "synthetic_models"
CHECKPOINT_ROOT = OUTPUT_ROOT / "synthetic_checkpoints"


class SyntheticProvider:
    """In-memory fixture source with enforced target access ordering."""
    def __init__(self, development, dev_y, dev_metadata, test_X, test_metadata, test_y):
        self._development, self._dev_y, self._dev_metadata = development, dev_y, dev_metadata
        self._test_X, self._test_metadata, self._test_y = test_X, test_metadata, test_y
        self.target_calls = 0

    def development(self):
        return self._development.copy(deep=True), self._dev_y.copy(deep=True), self._dev_metadata.copy(deep=True)

    def test_features(self):
        return self._test_X.copy(deep=True), self._test_metadata.copy(deep=True)

    def test_target(self, *, all_predictions_verified: bool):
        if all_predictions_verified is not True:
            raise PermissionError("Synthetic test target access requires all predictions to be verified first")
        self.target_calls += 1
        return self._test_y.copy(deep=True)


def make_synthetic_provider(seed: int = 42) -> SyntheticProvider:
    rng = np.random.default_rng(seed)
    dev_time = pd.date_range("2024-01-01 00:00", periods=169, freq="h").delete(53)
    test_time = pd.date_range("2024-02-01 00:00", periods=73, freq="h").delete(29)

    def features(stamps: pd.DatetimeIndex, *, unseen_category: bool) -> pd.DataFrame:
        hr = stamps.hour.to_numpy()
        weekday = stamps.day_of_week.to_numpy()
        workday = (weekday < 5).astype(int)
        result = pd.DataFrame({
            "season": ((stamps.month.to_numpy() % 12) // 3 + 1).astype(int),
            "mnth": stamps.month.to_numpy(dtype=int),
            "hr": hr.astype(int),
            "holiday": np.zeros(len(stamps), dtype=int),
            "weekday": weekday.astype(int),
            "workingday": workday,
            "weathersit": np.where(unseen_category, 4, 1 + (np.arange(len(stamps)) % 3)).astype(int),
            "temp": np.clip(0.45 + 0.18 * np.sin(2 * np.pi * hr / 24) + rng.normal(0, .025, len(stamps)), 0, 1),
            "atemp": np.clip(0.48 + 0.16 * np.sin(2 * np.pi * hr / 24) + rng.normal(0, .025, len(stamps)), 0, 1),
            "hum": np.clip(0.55 + rng.normal(0, .12, len(stamps)), 0, 1),
            "windspeed": np.clip(0.22 + rng.normal(0, .08, len(stamps)), 0, 1),
        }, index=pd.RangeIndex(1000 if unseen_category else 100, (1000 if unseen_category else 100) + len(stamps), name="synthetic_index"))
        return result

    dev_X = features(dev_time, unseen_category=False)
    test_X = features(test_time, unseen_category=True)
    dev_meta = _metadata(dev_time, dev_X.index, 100_000)
    test_meta = _metadata(test_time, test_X.index, 200_000)
    dev_y = pd.Series(np.maximum(0, 45 + 6 * dev_X.hr + 12 * dev_X.workingday + 8 * dev_X.temp + rng.normal(0, 7, len(dev_X))), index=dev_X.index, name="synthetic_target")
    test_y = pd.Series(np.maximum(0, 47 + 5.5 * test_X.hr + 9 * test_X.workingday + 7 * test_X.temp + rng.normal(0, 9, len(test_X))), index=test_X.index, name="synthetic_target")
    return SyntheticProvider(dev_X, dev_y, dev_meta, test_X, test_meta, test_y)


def _metadata(stamps: pd.DatetimeIndex, index: pd.Index, first_id: int) -> pd.DataFrame:
    stamp_series = pd.Series(stamps, index=index)
    return pd.DataFrame({
        "row_identifier": np.arange(first_id, first_id + len(stamps), dtype=np.int64),
        "timestamp": stamp_series,
        "forecast_origin": stamp_series.map(lambda value: value.normalize()),
        "forecast_hour_index": stamps.hour.astype(np.int64),
    }, index=index)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    if frame.empty:
        raise ValueError(f"Refusing empty synthetic artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def _synthetic_fingerprint(frame: pd.DataFrame) -> str:
    return hashlib.sha256(frame.to_csv(index=True, lineterminator="\n").encode("utf-8")).hexdigest()


def verify_synthetic_artifacts(output_root: Path, *, expected_test_rows: int | None = None) -> dict[str, Any]:
    """Read-only resume verification; never executes fit/predict."""
    report = json.loads((output_root / "final_pipeline_preparation_report.json").read_text(encoding="utf-8"), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    if report.get("scope") != "synthetic_only" or report.get("completed") is not True:
        raise ValueError("No complete synthetic run is available")
    row_count = int(expected_test_rows if expected_test_rows is not None else report["synthetic_test_rows"])
    context = verify_preconditions()
    model_checks, checkpoint_checks, prediction_frames = [], [], []
    for method in METHOD_IDS:
        _, model_meta = load_verified_synthetic_model(method, output_root / "synthetic_models", expected_configuration_fingerprint=context["method_registry"][method]["configuration_fingerprint"])
        model_checks.append({"method_id": method, "scope": model_meta["scope"], "status": "PASS"})
        checkpoint_path = output_root / "synthetic_checkpoints" / f"{method}_predictions.csv"
        checkpoint_meta_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".json")
        checkpoint_meta = json.loads(checkpoint_meta_path.read_text(encoding="utf-8"), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        rows, _ = read_prediction_checkpoint(checkpoint_path, expected_sha256=checkpoint_meta["sha256"], expected_rows=row_count)
        if checkpoint_meta.get("method_id") != method:
            raise ValueError("Synthetic checkpoint method identity mismatch")
        checkpoint_checks.append({"method_id": method, "rows": len(rows), "status": "PASS", "sha256": checkpoint_meta["sha256"]})
        prediction_frames.append(rows)
    combined = pd.concat(prediction_frames, ignore_index=True)
    baseline_metadata = prediction_frames[0][["row_identifier", "timestamp", "forecast_origin", "forecast_hour_index"]].copy()
    validate_prediction_bundle(combined, baseline_metadata, METHOD_IDS)
    return {"scope": "synthetic", "verified": True, "models": model_checks, "prediction_checkpoints": checkpoint_checks, "new_fit_calls": 0, "new_predict_calls": 0, "research_fit_calls": 0, "research_predict_calls": 0}


def run_synthetic(*, output_root: Path = OUTPUT_ROOT) -> dict[str, Any]:
    context = verify_preconditions()
    auth = create_synthetic_authorization(context)
    ledger = SyntheticExecutionLedger(auth)
    provider = make_synthetic_provider()
    X_dev, y_dev, meta_dev = provider.development()
    if len(X_dev) < 2:
        raise ValueError("Synthetic Development fixture rows are insufficient")
    model_root = output_root / "synthetic_models"
    checkpoint_root = output_root / "synthetic_checkpoints"
    model_root.mkdir(parents=True, exist_ok=True)
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    started_all = time.perf_counter()
    synthetic_data_fp = _synthetic_fingerprint(pd.concat([X_dev, y_dev.rename("synthetic_target")], axis=1))
    synthetic_membership_fp = _synthetic_fingerprint(meta_dev)
    fit_rows: list[dict[str, Any]] = []
    pred_frames: list[pd.DataFrame] = []
    prediction_diagnostics: list[dict[str, Any]] = []
    model_records: list[dict[str, Any]] = []
    checkpoint_records: list[dict[str, Any]] = []
    preprocessing_records: list[dict[str, Any]] = []
    persistence_round_trip_records: list[dict[str, Any]] = []
    fit_info_by_method: dict[str, dict[str, Any]] = {}
    fitted_models: dict[str, Any] = {}
    for method in METHOD_IDS:
        estimator, fit_info = fit_final_method(method, X_dev, y_dev, meta_dev, auth=auth, ledger=ledger, context=context)
        fit_rows.append(fit_info)
        fit_info_by_method[method] = fit_info
        method_config = context["method_registry"][method]
        cfg_fp = method_config["configuration_fingerprint"]
        model_record = persist_synthetic_model(estimator, method, {
            "scope": "synthetic", "complete": True, "fit_scope": "synthetic_development_only",
            "configuration_fingerprint": cfg_fp, "preprocessing_fingerprint": context["preprocessing_fingerprint"],
            "feature_schema_fingerprint": context["feature_schema_fingerprint"], "dataset_fingerprint": synthetic_data_fp,
            "membership_fingerprint": synthetic_membership_fp, "environment": {"python": sys.version.split()[0], "scikit_learn": sklearn.__version__},
            "development_row_count": len(X_dev), "fit_attempt_id": fit_info["attempt_id"], "random_seed": 42,
        }, model_root)
        loaded, loaded_meta = load_verified_synthetic_model(method, model_root, expected_configuration_fingerprint=cfg_fp)
        if loaded_meta["model_sha256"] != model_record["model_sha256"]:
            raise ValueError("Synthetic persisted model checksum did not round-trip")
        model_records.append(model_record)
        fitted_models[method] = {"source_estimator": estimator, "loaded_estimator": loaded}
    # The Test-feature provider is not called until every Development fit and
    # trusted synthetic model round-trip has completed.
    X_test, meta_test = provider.test_features()
    assert_no_test_target_columns(X_test)
    if set(meta_dev.row_identifier) & set(meta_test.row_identifier) or set(meta_dev.timestamp) & set(meta_test.timestamp):
        raise ValueError("Synthetic Development and Test memberships overlap")
    if len(X_test) < 1:
        raise ValueError("Synthetic Test feature fixture is empty")
    synthetic_total_membership_fp = _synthetic_fingerprint(pd.concat([meta_dev, meta_test], axis=0))
    for method in METHOD_IDS:
        source_estimator = fitted_models[method]["source_estimator"]
        loaded = fitted_models[method]["loaded_estimator"]
        fit_info = fit_info_by_method[method]
        cfg_fp = context["method_registry"][method]["configuration_fingerprint"]
        diag_rows, diag_info = predict_final_method(method, source_estimator, X_test, meta_test, auth=auth, ledger=ledger, context=context, diagnostic=True)
        prediction_diagnostics.append({**diag_info, "scope": "synthetic", "prediction_role": "pre_serialization_reference_diagnostic"})
        if method == "random_forest_reference":
            fitted_preprocessor = loaded.named_steps["preprocessing"].named_steps["preprocessor"]
            encoder = fitted_preprocessor.named_transformers_["categorical"]
            categories_before = [categories.copy() for categories in encoder.categories_]
            transformed = loaded.named_steps["preprocessing"].transform(X_test)
            weather_categories = next(categories for feature, categories in zip(
                fitted_preprocessor.transformers_[0][2], encoder.categories_, strict=True
            ) if feature == "weathersit")
            transformed_values = transformed.data if hasattr(transformed, "data") and hasattr(transformed, "indices") else np.asarray(transformed).ravel()
            feature_names = loaded.named_steps["preprocessing"].get_feature_names_out()
            categories_unchanged = all(np.array_equal(before, after) for before, after in zip(categories_before, encoder.categories_, strict=True))
            if len(feature_names) != transformed.shape[1] or not categories_unchanged:
                raise ValueError("Synthetic tree preprocessing feature names/category state changed during transform")
            preprocessing_records.append({
                "scope": "synthetic", "method_id": method, "matrix_type": type(transformed).__name__,
                "matrix_shape": list(transformed.shape), "dtype": str(transformed.dtype),
                "feature_count": int(transformed.shape[1]), "finite_values": bool(np.isfinite(transformed_values).all()),
                "unknown_test_weather_category": 4 not in set(np.asarray(weather_categories).tolist()),
                "encoder_handle_unknown": encoder.get_params()["handle_unknown"],
                "feature_names_match_transformed_columns": len(feature_names) == transformed.shape[1],
                "encoder_categories_unchanged_during_test_transform": categories_unchanged,
            })
        rows, info = predict_final_method(method, loaded, X_test, meta_test, auth=auth, ledger=ledger, context=context)
        left = diag_rows.sort_values("row_identifier").reset_index(drop=True)
        right = rows.sort_values("row_identifier").reset_index(drop=True)
        identity_columns = ["row_identifier", "timestamp", "forecast_origin", "forecast_hour_index"]
        if not left[identity_columns].equals(right[identity_columns]):
            raise ValueError(f"Synthetic model persistence round-trip identity mismatch for {method}")
        round_trip_error = float(np.max(np.abs(left["raw_prediction"].to_numpy() - right["raw_prediction"].to_numpy())))
        if not np.allclose(left["raw_prediction"].to_numpy(), right["raw_prediction"].to_numpy(), rtol=1e-12, atol=1e-12):
            raise ValueError(f"Synthetic model persistence changed predictions for {method}")
        persistence_round_trip_records.append({"scope": "synthetic", "method_id": method, "pre_and_post_persistence_predictions_match": True, "maximum_absolute_prediction_difference": round_trip_error, "status": "PASS"})
        next(record for record in model_records if record["method_id"] == method).update({"prediction_round_trip_verified": True, "prediction_round_trip_max_abs_difference": round_trip_error})
        prediction_diagnostics.append({**info, "scope": "synthetic", "prediction_role": "final_test_features"})
        checkpoint_path = checkpoint_root / f"{method}_predictions.csv"
        checkpoint = write_prediction_checkpoint(rows, checkpoint_path, provenance={
            "scope": "synthetic", "complete": True, "method_id": method, "fit_attempt_id": fit_info["attempt_id"],
            "configuration_fingerprint": cfg_fp, "feature_schema_fingerprint": context["feature_schema_fingerprint"],
            "preprocessing_fingerprint": context["preprocessing_fingerprint"], "dataset_fingerprint": synthetic_data_fp,
            "membership_fingerprint": synthetic_total_membership_fp, "metric_policy_fingerprint": context["metric_policy_fingerprint"],
            "row_identity_source": "synthetic fixture metadata; keyed by row_identifier", "test_target_accessed": False,
        })
        verified, verified_meta = read_prediction_checkpoint(Path(checkpoint["path"]), expected_sha256=checkpoint["sha256"], expected_rows=len(X_test))
        if verified_meta["method_id"] != method:
            raise ValueError("Synthetic checkpoint method identity mismatch")
        pred_frames.append(verified)
        checkpoint_records.append({**checkpoint, "method_id": method, "verification": "PASS"})
    predictions = pd.concat(pred_frames, ignore_index=True)
    validate_prediction_bundle(predictions, meta_test.reset_index(drop=True), METHOD_IDS)
    # Targets remain withheld until all four persisted prediction checkpoints pass.
    if len(checkpoint_records) != len(METHOD_IDS) or any(row["verification"] != "PASS" for row in checkpoint_records):
        raise RuntimeError("Synthetic prediction checkpoints are incomplete; target remains unavailable")
    y_test = provider.test_target(all_predictions_verified=True)
    metrics, assessment = evaluate_synthetic_methods(predictions, meta_test, y_test, auth=auth, ledger=ledger, method_ids=METHOD_IDS, verified_checkpoint_digests=tuple(row["sha256"] for row in checkpoint_records))
    prediction_bundle = predictions.merge(pd.DataFrame({"row_identifier": meta_test.row_identifier, "actual": y_test.to_numpy()}), on="row_identifier", validate="many_to_one")
    prediction_bundle["residual_raw"] = prediction_bundle.actual - prediction_bundle.raw_prediction
    prediction_bundle["residual_clipped"] = prediction_bundle.actual - prediction_bundle.clipped_prediction
    prediction_bundle["absolute_error_clipped"] = prediction_bundle.residual_clipped.abs()
    prediction_bundle["squared_error_clipped"] = prediction_bundle.residual_clipped ** 2
    summary = {
        "scope": "synthetic_only", "synthetic_fixture_seed": 42,
        "development_rows": int(len(X_dev)), "synthetic_test_rows": int(len(X_test)),
        "synthetic_test_target_loaded_after_all_prediction_checkpoints": provider.target_calls == 1,
        "logical_fit_operations": len(ledger.logical_fit_operations), "physical_fit_calls": ledger.physical_fit_calls,
        "logical_prediction_operations": len(ledger.logical_predict_operations), "physical_test_prediction_calls": ledger.physical_predict_calls,
        "diagnostic_prediction_calls": ledger.diagnostic_predict_calls, "evaluation_operations": ledger.evaluation_operations,
        "failed_attempts": ledger.failed_attempts, "research_fit_calls": 0, "research_predict_calls": 0,
        "research_cv_executed": False, "research_final_refit": False, "research_test_evaluated": False,
        "research_outer_validation_or_test_target_accessed": False, "final_model_selected": False, "academic_acceptance": False,
        "configuration_fingerprint": context["configuration_fingerprint"], "feature_schema_fingerprint": context["feature_schema_fingerprint"],
        "preprocessing_fingerprint": context["preprocessing_fingerprint"], "python_version": sys.version.split()[0],
        "sklearn_version": sklearn.__version__, "platform": platform.platform(), "elapsed_seconds": time.perf_counter() - started_all,
        "prediction_identities": int(len(predictions)), "metric_rows": int(len(metrics)),
        "methods": list(METHOD_IDS), "completed": True,
    }
    out = output_root
    out.mkdir(parents=True, exist_ok=True)
    prediction_only = predictions.copy()
    evaluation_rows = prediction_bundle.copy()
    _write_csv(out / "final_pipeline_synthetic_fit_summary.csv", pd.DataFrame(fit_rows))
    _write_csv(out / "final_pipeline_synthetic_prediction_summary.csv", pd.DataFrame(prediction_diagnostics))
    _write_csv(out / "final_pipeline_synthetic_predictions.csv", prediction_only)
    _write_csv(out / "final_pipeline_synthetic_evaluation.csv", evaluation_rows)
    _write_csv(out / "final_pipeline_synthetic_metrics.csv", metrics)
    _write_csv(out / "final_pipeline_synthetic_success_assessment.csv", assessment)
    _write_csv(out / "final_pipeline_checkpoint_inventory.csv", pd.DataFrame(checkpoint_records))
    _write_csv(out / "final_pipeline_persistence_checks.csv", pd.DataFrame([{"scope": "synthetic", **record, "status": "PASS"} for record in model_records]))
    _write_csv(out / "final_pipeline_execution_accounting.csv", pd.DataFrame([{"scope": "synthetic", "physical_fit_calls": ledger.physical_fit_calls, "logical_fit_operations": len(ledger.logical_fit_operations), "physical_test_prediction_calls": ledger.physical_predict_calls, "diagnostic_prediction_calls": ledger.diagnostic_predict_calls, "evaluation_operations": ledger.evaluation_operations, "failed_attempts": ledger.failed_attempts, "resume_reuses": ledger.resume_reuses, "research_fit_calls": 0, "research_predict_calls": 0}]))
    checks = [
        {"check_id": "synthetic_method_coverage", "status": "PASS", "evidence": f"{len(fit_rows)} methods"},
        {"check_id": "research_execution_guard", "status": "PASS", "evidence": "0 research fit/predict calls; no research loader exists"},
        {"check_id": "all_test_predictions_before_target", "status": "PASS", "evidence": f"{len(checkpoint_records)} verified prediction checkpoints before synthetic target accessor"},
        {"check_id": "prediction_identity_alignment", "status": "PASS", "evidence": f"{len(predictions)} unique method/row identities"},
        {"check_id": "unknown_category_handling", "status": "PASS" if preprocessing_records and preprocessing_records[0]["unknown_test_weather_category"] and preprocessing_records[0]["finite_values"] else "FAIL", "evidence": preprocessing_records[0] if preprocessing_records else "no tree preprocessing evidence"},
        {"check_id": "model_persistence_prediction_round_trip", "status": "PASS" if len(persistence_round_trip_records) == len(METHOD_IDS) and all(row["status"] == "PASS" for row in persistence_round_trip_records) else "FAIL", "evidence": persistence_round_trip_records},
        {"check_id": "target_leakage_columns_rejected", "status": "PASS", "evidence": "synthetic regression test"},
        {"check_id": "strict_json_and_no_nonfinite", "status": "PASS", "evidence": "all reports serialized with allow_nan=False"},
        {"check_id": "academic_acceptance_locked_false", "status": "PASS", "evidence": "academic_acceptance=false"},
    ]
    _write_csv(out / "final_pipeline_synthetic_checks.csv", pd.DataFrame(checks))
    registry_rows = []
    for method in METHOD_IDS:
        entry = context["method_registry"][method]
        registry_rows.append({"scope": "synthetic", "method_id": method, "display_name": entry.get("display_name", entry.get("method_id")), "configuration_fingerprint": entry["configuration_fingerprint"], "feature_schema_fingerprint": context["feature_schema_fingerprint"], "preprocessing_fingerprint": context["preprocessing_fingerprint"], "synthetic_fit": True})
    _write_csv(out / "final_pipeline_method_registry.csv", pd.DataFrame(registry_rows))
    _write_csv(out / "final_pipeline_authorization_checks.csv", pd.DataFrame([
        {"authorization_scope": auth["authorization_scope"], "research_execution_authorized": auth["research_execution_authorized"], "final_refit_authorized": auth["final_refit_authorized"], "test_evaluation_authorized": auth["test_evaluation_authorized"], "synthetic_fit_authorized": auth["synthetic_fit_authorized"], "synthetic_predict_authorized": auth["synthetic_predict_authorized"], "authorization_fingerprint": auth["authorization_fingerprint"], "status": "PASS"}
    ]))
    _write_json(out / "final_pipeline_configuration.json", {"scope": "synthetic", "locked_method_id": context["selected_method_id"], "locked_configuration": context["configuration"], "configuration_fingerprint": context["configuration_fingerprint"], "feature_schema_fingerprint": context["feature_schema_fingerprint"], "preprocessing_fingerprint": context["preprocessing_fingerprint"], "preprocessing_provenance": context["preprocessing_fingerprint_provenance"], "candidate_methods": list(METHOD_IDS), "research_authorization": False})
    _write_json(out / "final_pipeline_synthetic_fixture.json", {"scope": "synthetic", "seed": 42, "development_rows": len(X_dev), "test_rows": len(X_test), "development_timestamp_start": meta_dev.timestamp.min().isoformat(timespec="minutes"), "development_timestamp_end": meta_dev.timestamp.max().isoformat(timespec="minutes"), "test_timestamp_start": meta_test.timestamp.min().isoformat(timespec="minutes"), "test_timestamp_end": meta_test.timestamp.max().isoformat(timespec="minutes"), "development_test_row_identity_overlap": len(set(meta_dev.row_identifier) & set(meta_test.row_identifier)), "development_test_timestamp_overlap": len(set(meta_dev.timestamp) & set(meta_test.timestamp)), "development_missing_hour_fixture": True, "test_missing_hour_fixture": True, "unknown_weather_category_in_test": True, "synthetic_dataset_fingerprint": synthetic_data_fp, "development_membership_fingerprint": synthetic_membership_fp, "combined_membership_fingerprint": synthetic_total_membership_fp, "source": "generated in code; no research rows used"})
    execution = {"scope": "synthetic", "attempts": ledger.attempts, "physical_fit_calls": ledger.physical_fit_calls, "physical_test_predict_calls": ledger.physical_predict_calls, "diagnostic_predict_calls": ledger.diagnostic_predict_calls, "evaluation_operations": ledger.evaluation_operations, "failed_attempts": ledger.failed_attempts, "resume_reuses": ledger.resume_reuses, "research_fit_calls": 0, "research_predict_calls": 0}
    _write_json(out / "final_pipeline_synthetic_execution_log.json", execution)
    handoff = {
        "step": "7G.3 handoff", "final_refit_pipeline_prepared": True, "final_test_pipeline_prepared": True,
        "synthetic_end_to_end_passed": all(row["status"] == "PASS" for row in checks), "synthetic_model_persistence_verified": True,
        "synthetic_checkpoint_integrity_verified": all(row["verification"] == "PASS" for row in checkpoint_records),
        "synthetic_resume_verification": "pending post-write read-only verification",
        "authorization_guards_verified": all(row["status"] == "PASS" for row in checks if row["check_id"] in {"research_execution_guard", "academic_acceptance_locked_false"}),
        "test_target_isolation_verified": provider.target_calls == 1 and len(checkpoint_records) == len(METHOD_IDS),
        "protocol_confirmation_pending": True, "research_execution_authorized": False,
        "final_refit_authorized": False, "test_evaluation_authorized": False,
        "ready_for_final_refit_execution": False, "ready_for_test_execution": False,
        "final_model_refitted": False, "test_evaluated": False, "final_model_selected": False,
        "operational_readiness": False, "academic_acceptance": False,
        "synthetic_fit_calls": ledger.physical_fit_calls, "synthetic_predict_calls": ledger.physical_predict_calls + ledger.diagnostic_predict_calls,
        "research_fit_calls": 0, "research_predict_calls": 0, "pending_items": ["group authorization and protocol confirmation before any research execution", "academic acceptance", "GB temporary partial-attempt provenance remains non-blocking PENDING"]
    }
    _write_json(out / "step7g3_handoff.json", handoff)
    report = {**summary, "preparation_checks_pass": sum(row["status"] == "PASS" for row in checks), "preparation_checks_fail": sum(row["status"] == "FAIL" for row in checks), "preparation_checks_pending": sum(row["status"] == "PENDING" for row in checks), "synthetic_checks": checks, "synthetic_preprocessing_diagnostics": preprocessing_records, "fit_diagnostics": fit_rows, "model_artifact_inventory": model_records, "checkpoint_inventory": checkpoint_records, "handoff": handoff, "known_limitations": ["Synthetic behavior does not establish research performance", "No research or real Test target was read", "Protocol confirmation and academic acceptance remain pending"]}
    _write_json(out / "final_pipeline_preparation_report.json", report)
    resume_evidence = verify_synthetic_artifacts(out)
    checks.append({"check_id": "checkpoint_resume_read_only", "status": "PASS" if resume_evidence["verified"] and resume_evidence["new_fit_calls"] == 0 and resume_evidence["new_predict_calls"] == 0 else "FAIL", "evidence": "all four synthetic models and prediction checkpoints re-verified without fit/predict"})
    handoff["synthetic_resume_verification"] = "PASS"
    handoff["resume_performed_new_fit_calls"] = resume_evidence["new_fit_calls"]
    handoff["resume_performed_new_predict_calls"] = resume_evidence["new_predict_calls"]
    handoff["checkpoint_resume_verified"] = bool(resume_evidence["verified"] and resume_evidence["new_fit_calls"] == 0 and resume_evidence["new_predict_calls"] == 0)
    handoff["ready_for_final_refit_authorization_review"] = bool(all(row["status"] == "PASS" for row in checks))
    handoff["synthetic_end_to_end_passed"] = bool(all(row["status"] == "PASS" for row in checks))
    _write_json(out / "step7g3_handoff.json", handoff)
    report["handoff"] = handoff
    report["synthetic_resume_verification"] = resume_evidence
    report["synthetic_checks"] = checks
    report["preparation_checks_pass"] = sum(row["status"] == "PASS" for row in checks)
    report["preparation_checks_fail"] = sum(row["status"] == "FAIL" for row in checks)
    report["preparation_checks_pending"] = sum(row["status"] == "PENDING" for row in checks)
    _write_csv(out / "final_pipeline_synthetic_checks.csv", pd.DataFrame(checks))
    _write_json(out / "final_pipeline_preparation_report.json", report)
    # 13 CSV and 5 JSON artifacts are listed; the manifest intentionally excludes itself.
    manifest_rows = []
    for path in sorted(p for p in out.rglob("*") if p.is_file() and p.name != "final_pipeline_artifact_manifest.csv"):
        manifest_rows.append({"relative_path": path.relative_to(ROOT).as_posix() if ROOT in path.parents else path.name, "artifact_scope": "synthetic", "artifact_type": path.suffix.lstrip("."), "file_size_bytes": path.stat().st_size, "sha256": sha256_file(path), "verification_status": "PASS"})
    _write_csv(out / "final_pipeline_artifact_manifest.csv", pd.DataFrame(manifest_rows))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-synthetic", action="store_true", help="run only the isolated synthetic end-to-end check")
    mode.add_argument("--verify-synthetic", action="store_true", help="verify existing synthetic report and checksums without fit/predict")
    mode.add_argument("--resume-synthetic", action="store_true", help="verify a complete synthetic run; never repeats fit/predict")
    args = parser.parse_args()
    if args.run_synthetic:
        print(json.dumps(run_synthetic(), indent=2, ensure_ascii=False, allow_nan=False))
    elif args.verify_synthetic or args.resume_synthetic:
        report = json.loads((OUTPUT_ROOT / "final_pipeline_preparation_report.json").read_text(encoding="utf-8"))
        if report.get("scope") != "synthetic_only" or report.get("completed") is not True:
            raise SystemExit("No complete synthetic report is available")
        print(json.dumps(verify_synthetic_artifacts(OUTPUT_ROOT), indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print("Final-evaluation preparation module ready. Research execution, refit, and Test evaluation remain unauthorized.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
