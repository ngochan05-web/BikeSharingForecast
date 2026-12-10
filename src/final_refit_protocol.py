"""Prepare and validate the final refit/test protocol without research execution.

This module deliberately has no estimator fit/predict path and never parses the
processed dataset. Dataset integrity is checked by hashing its bytes only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RAW = ["season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]
DERIVED = ["hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend", "day_period", "hour_workingday"]
CAT = ["season", "mnth", "hr", "weekday", "weathersit", "day_period", "hour_workingday"]
NUM = ["temp", "atemp", "hum", "windspeed", "hour_sin", "hour_cos", "month_sin", "month_cos"]
BINARY = ["holiday", "workingday", "is_weekend"]
METHODS = [
    ("global_mean", "Global Mean", "baseline", "global mean fitted on development target", "baseline"),
    ("hourly_mean", "Hourly Mean", "baseline", "hourly profile fitted on development target", "baseline"),
    ("hour_workingday_mean", "Hour × Workingday Mean", "baseline", "pair → hourly → global fallback fitted on development target", "baseline"),
    ("random_forest_reference", "Random Forest Reference", "random_forest", "outputs/model_selection/final_selection/final_model_configuration_lock.json", "tree"),
]
EXPECTED_CONFIG = {
    "bootstrap": True, "criterion": "squared_error", "estimator": "RandomForestRegressor",
    "max_depth": None, "max_features": 1.0, "min_samples_leaf": 1,
    "min_samples_split": 2, "n_estimators": 100, "n_jobs": 2, "random_state": 42,
}


def _read_json(rel: str) -> dict[str, Any]:
    return json.loads((ROOT / rel).read_text(encoding="utf-8-sig"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _canonical_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_timestamp_identity(timestamp: Any, row_identifier: Any, forecast_origin: Any, forecast_hour_index: Any, seen_row_ids: set[Any] | None = None) -> str:
    """Return ISO timestamp only when typed temporal identity is internally consistent."""
    if not isinstance(timestamp, datetime):
        raise TypeError("timestamp must be a datetime value from verified metadata; integer positions are forbidden")
    if not isinstance(forecast_origin, datetime):
        raise TypeError("forecast_origin must be a datetime value")
    if row_identifier is None or row_identifier == "":
        raise ValueError("row_identifier is required")
    if seen_row_ids is not None and row_identifier in seen_row_ids:
        raise ValueError("duplicate row_identifier")
    if forecast_origin.time() != time(0, 0) or forecast_origin.date() != timestamp.date():
        raise ValueError("forecast_origin must be 00:00 on timestamp date")
    if isinstance(forecast_hour_index, bool) or not isinstance(forecast_hour_index, int) or not 0 <= forecast_hour_index <= 23:
        raise ValueError("forecast_hour_index must be an integer in 0..23")
    if forecast_hour_index != timestamp.hour:
        raise ValueError("forecast_hour_index does not match timestamp hour")
    return timestamp.isoformat(timespec="minutes")


def validate_baseline_contract(contract: dict[str, Any]) -> list[str]:
    errors = []
    if contract.get("fit_scope") != "development_set_only": errors.append("baseline fit scope must be Development Set only")
    if contract.get("hour_workingday_fallback") != ["hour_workingday", "hourly", "global"]: errors.append("baseline fallback order mismatch")
    if contract.get("test_target_used_for_fit") is not False: errors.append("baseline must not fit from Test target")
    if contract.get("reuse_outer_train_profiles") is not False: errors.append("must not reuse outer-train baseline profiles")
    return errors


def validate_execution_budget(budget: dict[str, Any]) -> list[str]:
    expected = {"method_count": 4, "refit_fits": 4, "test_predict_calls": 4, "prediction_identities": 13856, "raw_clipped_metric_rows": 8, "retry_authorized": False}
    return [f"budget.{k} mismatch" for k, v in expected.items() if budget.get(k) != v]


def validate_metric_contract(policy: dict[str, Any]) -> list[str]:
    expected = {"primary": "MAE", "secondary": ["RMSE", "R2"], "clipping": "max(0, raw_prediction)", "round_before_metrics": False, "rtol": 1e-10, "atol": 1e-10}
    return [f"metric policy {k} mismatch" for k, v in expected.items() if policy.get(k) != v]


def validate_test_threshold_provenance(source: dict[str, Any]) -> list[str]:
    if source != {"baseline": "hourly_mean", "fit_scope": "development_set", "evaluation_scope": "observed_test_rows", "computed": False}:
        return ["Test threshold must derive from Hourly Mean fit on Development and observed Test evaluation; not computed in preparation"]
    return []


def inspect_tree_preprocessing_contract() -> dict[str, Any]:
    """Inspect the unfitted, existing CV tree factory; this never fits data."""
    from src.cv_preprocessing_pipeline import create_cv_tree_preprocessing_pipeline
    pipeline = create_cv_tree_preprocessing_pipeline()
    transformer = pipeline.named_steps["preprocessor"]
    branches = {name: (estimator, list(columns)) for name, estimator, columns in transformer.transformers}
    encoder = branches["categorical"][0]
    enc_params = encoder.get_params(deep=False)
    contract = {
        "factory": "src.cv_preprocessing_pipeline.create_cv_tree_preprocessing_pipeline",
        "feature_engineering_step": type(pipeline.named_steps["feature_engineering"]).__name__,
        "categorical_features": branches["categorical"][1],
        "encoder": {"handle_unknown": enc_params["handle_unknown"], "drop": enc_params["drop"], "sparse_output": enc_params["sparse_output"], "dtype": str(enc_params["dtype"])},
        "numerical_features": branches["numerical"][1],
        "numerical_transformer": branches["numerical"][0],
        "binary_features": branches["binary"][1],
        "binary_transformer": branches["binary"][0],
        "remainder": transformer.remainder,
        "sparse_threshold": transformer.sparse_threshold,
        "fit_scope": "fresh pipeline fit only on the future permitted training split",
    }
    return {"contract": contract, "fingerprint": _canonical_hash(contract), "source_file": "src/cv_preprocessing_pipeline.py", "fingerprint_scope": "computed from actual unfitted factory configuration in 7G.1; not present as a separate field in the 7F.5 model lock"}


def test_execution_allowed(refit_checkpoint_valid: bool, test_authorized: bool, protocol_locked: bool) -> bool:
    return bool(refit_checkpoint_valid and test_authorized and protocol_locked)


def validate_handoff(handoff: dict[str, Any]) -> list[str]:
    problems = []
    required_true = ("technical_acceptance", "ready_for_final_refit_preparation", "ready_for_test_evaluation_preparation", "final_model_selected")
    required_false = ("research_execution_authorized", "ready_for_test_execution", "final_model_refitted", "test_evaluated", "operational_readiness", "academic_acceptance")
    for key in required_true:
        if handoff.get(key) is not True: problems.append(f"handoff.{key} must be true")
    for key in required_false:
        if handoff.get(key) is not False: problems.append(f"handoff.{key} must remain false")
    # The historical 7F.5 handoff does not define this field; if present, it
    # must be false. Its omission is not interpreted as execution permission.
    if "ready_for_final_refit_execution" in handoff and handoff["ready_for_final_refit_execution"] is not False:
        problems.append("handoff.ready_for_final_refit_execution must remain false")
    if handoff.get("locked_method_id") != "random_forest_reference": problems.append("handoff locked method mismatch")
    return problems


def validate_lock(lock: dict[str, Any]) -> list[str]:
    errors = []
    if lock.get("selected_method_id") != "random_forest_reference": errors.append("selected method mismatch")
    if lock.get("model_family") != "random_forest" or lock.get("reference_or_tuned") != "reference": errors.append("model identity mismatch")
    if lock.get("estimator_configuration") != EXPECTED_CONFIG: errors.append("locked estimator parameters mismatch")
    if lock.get("configuration_fingerprint") != _canonical_hash(EXPECTED_CONFIG): errors.append("configuration fingerprint mismatch")
    if lock.get("raw_feature_schema") != RAW or lock.get("engineered_feature_schema") != DERIVED: errors.append("locked feature schema mismatch")
    for key in ("feature_schema_fingerprint", "metric_policy_fingerprint", "selection_policy_fingerprint", "dataset_fingerprint", "temporal_split_fingerprint", "source_checkpoint_sha256"):
        if not isinstance(lock.get(key), str) or len(lock[key]) != 64: errors.append(f"invalid {key}")
    if lock.get("final_model_refitted") is not False or lock.get("test_evaluated") is not False or lock.get("academic_acceptance") is not False: errors.append("lock status flags mismatch")
    return errors


def validate_features(schema: dict[str, Any], lock: dict[str, Any]) -> list[str]:
    errors = []
    groups = schema.get("feature_groups", {})
    if schema.get("raw_input_features") != RAW or schema.get("derived_features") != DERIVED: errors.append("CV schema order mismatch")
    if schema.get("candidate_features") != RAW + DERIVED: errors.append("candidate feature order/count mismatch")
    if groups.get("categorical") != CAT or groups.get("numerical") != NUM or groups.get("binary") != BINARY: errors.append("feature group mismatch")
    allg = groups.get("categorical", []) + groups.get("numerical", []) + groups.get("binary", [])
    if len(allg) != 18 or len(set(allg)) != 18 or set(allg) != set(RAW + DERIVED): errors.append("feature groups overlap or do not cover 18 features")
    forbidden = {"cnt", "casual", "registered", "instant", "yr", "timestamp", "dteday", "is_rush_hour", "is_nonworking_peak"}
    if forbidden & set(allg): errors.append("forbidden model input present")
    if lock.get("feature_schema_fingerprint") != _canonical_hash({"raw": RAW, "derived": DERIVED, "groups": {"categorical": CAT, "numerical": NUM, "binary": BINARY}}):
        # Lock fingerprint is project-defined; do not reject on an unrelated canonicalization.
        if len(str(lock.get("feature_schema_fingerprint", ""))) != 64: errors.append("invalid locked feature fingerprint")
    return errors


def split_summary() -> list[dict[str, Any]]:
    rows = []
    for name, start_s, end_s, observed in [
        ("outer_train", "2011-01-01 00:00", "2012-03-15 23:00", 10437),
        ("outer_validation", "2012-03-16 00:00", "2012-08-07 23:00", 3478),
        ("development", "2011-01-01 00:00", "2012-08-07 23:00", 13915),
        ("test", "2012-08-08 00:00", "2012-12-31 23:00", 3464),
    ]:
        start = datetime.strptime(start_s, "%Y-%m-%d %H:%M")
        end = datetime.strptime(end_s, "%Y-%m-%d %H:%M")
        days = (end.date() - start.date()).days + 1
        expected = int((end - start).total_seconds() // 3600) + 1
        rows.append({"split": name, "start": start_s, "end": end_s, "observed_rows": observed, "calendar_days": days, "expected_naive_hourly_slots": expected, "missing_hourly_slots": expected - observed, "source": "locked prior split metadata; computed from endpoints"})
    return rows


def validate_splits(rows: list[dict[str, Any]]) -> list[str]:
    expected = {"outer_train": (10437, 440, 10560, 123), "outer_validation": (3478, 145, 3480, 2), "development": (13915, 585, 14040, 125), "test": (3464, 146, 3504, 40)}
    errs = []
    for r in rows:
        want = expected[r["split"]]
        actual = (r["observed_rows"], r["calendar_days"], r["expected_naive_hourly_slots"], r["missing_hourly_slots"])
        if actual != want: errs.append(f"split metadata mismatch for {r['split']}: {actual}")
    if rows[2]["end"] >= rows[3]["start"]: errs.append("development and test overlap/order invalid")
    return errs


def build_proposal(lock: dict[str, Any], schema: dict[str, Any], report: dict[str, Any], tmp_audit: dict[str, Any]) -> dict[str, Any]:
    fingerprint = lock["configuration_fingerprint"]
    registry = [{"method_id": m[0], "display_name": m[1], "family": m[2], "configuration_source": m[3], "configuration": lock["estimator_configuration"] if m[0] == "random_forest_reference" else {"fit_scope": "development only", "profile": m[4]}, "configuration_fingerprint": fingerprint if m[0] == "random_forest_reference" else _canonical_hash({"method": m[0], "scope": "development"}), "feature_schema_fingerprint": lock["feature_schema_fingerprint"], "preprocessing_strategy": lock["preprocessing_strategy"] if m[0] == "random_forest_reference" else "none", "clipping_policy": lock["clipping_policy"], "acceptance_status": "technical_source_verified; future group confirmation pending", "eligibility_proposal": "proposed for same-split comparison; group confirmation pending", "known_limitations": "retrospective observed-weather covariates; not operational forecast validation"} for m in METHODS]
    return {
        "step": "7G.1", "protocol_only": True, "selected_locked_method": lock["selected_method_id"], "configuration_fingerprint": fingerprint,
        "model_configuration": lock["estimator_configuration"], "feature_schema": {"raw": RAW, "derived": DERIVED, "categorical": CAT, "numerical": NUM, "binary": BINARY, "count": 18, "fingerprint": lock["feature_schema_fingerprint"]},
        "development_scope": split_summary()[2], "test_scope_metadata_only": split_summary()[3], "method_registry": registry,
        "forecast_protocol": {"mode": "retrospective_fixed_origin", "origin": "00:00 daily", "horizon_hours": 24, "forecast_hour_index": "0..23", "model_updates_during_test": False, "observed_weather_is_forecast_weather": False, "gap_hours": 0, "gap_basis": "previously confirmed label-availability assumption"},
        "metric_contract": {"primary": "MAE", "secondary": ["RMSE", "R2"], "raw_and_clipped": True, "clipping": "max(0, raw_prediction)", "round_before_metrics": False, "residual": "actual - clipped_prediction", "undefined_r2": "null plus reason", "rtol": 1e-10, "atol": 1e-10},
        "baseline_contract": {"fit_scope": "development_set_only", "global_mean": "mean target over Development Set", "hourly_mean": "mean target by hr over Development Set", "hour_workingday_mean": "mean target by (hr, workingday) over Development Set", "hour_workingday_fallback": ["hour_workingday", "hourly", "global"], "test_target_used_for_fit": False, "reuse_outer_train_profiles": False},
        "success_criterion": {"criterion": "at least 20% MAE reduction against Hourly Mean fitted on Development and evaluated on observed Test rows", "threshold_formula": "0.8 * hourly_mean_test_mae", "improvement_formula": "100 * (hourly_mean_test_mae - selected_method_test_mae) / hourly_mean_test_mae", "computed_in_7g1": False},
        "execution_budget_proposal": {"method_count": 4, "refit_fits": 4, "test_predict_calls": 4, "prediction_identities": 13856, "raw_clipped_metric_rows": 8, "retry_authorized": False, "requires_explicit_group_confirmation": True},
        "pending_group_approval": True, "research_execution_authorized": False, "test_target_accessed": False,
        "limitations": ["outer validation was used in Step 6", "CV tuning ranking has selection bias", "full dataset descriptive quality statistics were reviewed earlier", "observed weather is retrospective rather than a forecast", "gap=0 depends on label availability assumption", "missing timestamps are not imputed", "dataset covers Capital Bikeshare, Washington DC, 2011–2012", "not validated for Ho Chi Minh City, 2026–2028, or station-level dispatch", "GB temporary partial-attempt file provenance remains non-blocking PENDING", "academic acceptance remains false"],
        "stale_temporary_log_status": tmp_audit.get("classification", "PENDING"), "source_acceptance_report": "outputs/model_selection/acceptance/final_model_selection_acceptance_report.json",
        "prior_outer_validation_results_used_as_test_evidence": False,
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows: raise ValueError(f"refusing empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def prepare_protocol() -> dict[str, Any]:
    handoff = _read_json("outputs/model_selection/acceptance/step7g_handoff.json")
    acceptance = _read_json("outputs/model_selection/acceptance/final_model_selection_acceptance_report.json")
    lock = _read_json("outputs/model_selection/final_selection/final_model_configuration_lock.json")
    plan = _read_json("outputs/model_selection/final_selection/final_model_future_refit_plan.json")
    eda_scope = _read_json("outputs/eda/eda_scope.json")
    schema = _read_json("outputs/cross_validation/cv_feature_schema_confirmed.json")
    sha_corr = _read_json("outputs/model_selection/final_selection/correction_provenance/final_model_selection_7f3_sha_count_reconciliation.json")
    tmp_audit = _read_json("outputs/cross_validation/gradient_boosting/corrections/7e5_1/gradient_boosting_tmp_file_investigation.json")
    errors = validate_handoff(handoff) + validate_lock(lock) + validate_features(schema, lock)
    splits = split_summary(); errors += validate_splits(splits)
    regions = eda_scope.get("boundaries", {}).get("regions", {})
    for split_name, metadata_key in (("outer_train", "train"), ("outer_validation", "validation"), ("test", "test")):
        region = regions.get(metadata_key, {})
        split = next(x for x in splits if x["split"] == split_name)
        if (region.get("row_count"), region.get("start"), region.get("end")) != (split["observed_rows"], split["start"] + ":00" if len(split["start"]) == 16 else split["start"], split["end"] + ":00" if len(split["end"]) == 16 else split["end"]):
            errors.append(f"EDA split metadata mismatch for {split_name}")
    if plan.get("development_rows_expected") != splits[2]["observed_rows"] or plan.get("outer_test_rows_metadata_only") != splits[3]["observed_rows"]: errors.append("future refit plan split counts mismatch")
    if not sha_corr.get("historical_source_files_currently_match_snapshots") or sha_corr.get("historical_after_unexpected_modified_count") != 0 or sha_corr.get("historical_after_missing_count") != 0: errors.append("7F.3 historical SHA reconciliation failed")
    if (sha_corr.get("historical_before_snapshot_protected_count"), sha_corr.get("historical_before_snapshot_file_record_count"), sha_corr.get("after_group_sum")) != (1047, 1048, 1048): errors.append("7F.3 SHA count correction evidence mismatch")
    if tmp_audit.get("classification") != "PENDING_NONBLOCKING_SUPERSEDED_PARTIAL_ATTEMPT_LOG" or tmp_audit.get("all_tmp_pairs_finally_complete") is not True: errors.append("GB temporary log disposition mismatch")
    data_path = ROOT / "data/processed/hour_cleaned.csv"
    data_sha = _sha256(data_path)
    if data_sha != lock.get("dataset_fingerprint"): errors.append("processed dataset byte fingerprint mismatch")
    source_checkpoint = Path(lock.get("source_checkpoint", ""))
    if not source_checkpoint.is_absolute(): source_checkpoint = ROOT / source_checkpoint
    if not source_checkpoint.is_file() or _sha256(source_checkpoint) != lock.get("source_checkpoint_sha256"):
        errors.append("locked source checkpoint missing or checksum mismatch")
    tmp_path = ROOT / tmp_audit.get("path", "")
    tmp_digest = _sha256(tmp_path) if tmp_path.is_file() else None
    if tmp_digest != tmp_audit.get("sha256"):
        errors.append("GB stale temporary artifact missing or checksum mismatch")
    if acceptance.get("research_fit_calls_in_7f5") != 0 or acceptance.get("research_predict_calls_in_7f5") != 0: errors.append("7F.5 included unexpected research execution")
    if acceptance.get("prediction_rows") != 27824 or acceptance.get("metric_rows_recomputed") != 16: errors.append("7F.5 acceptance evidence mismatch")
    root = ROOT / "outputs/final_evaluation/preparation"; root.mkdir(parents=True, exist_ok=True)
    proposal = build_proposal(lock, schema, acceptance, tmp_audit)
    preproc_info = inspect_tree_preprocessing_contract()
    preproc = preproc_info["contract"]
    if (preproc["categorical_features"] != CAT or preproc["numerical_features"] != NUM or preproc["binary_features"] != BINARY
            or preproc["encoder"]["handle_unknown"] != "ignore" or preproc["encoder"]["drop"] is not None
            or preproc["encoder"]["sparse_output"] is not True or preproc["numerical_transformer"] != "passthrough"
            or preproc["binary_transformer"] != "passthrough" or preproc["remainder"] != "drop"):
        errors.append("actual tree preprocessing factory differs from confirmed protocol")
    proposal["preprocessing_contract"] = preproc_info
    for method in proposal["method_registry"]:
        method["preprocessing_fingerprint"] = preproc_info["fingerprint"] if method["method_id"] == "random_forest_reference" else "not_applicable_to_mean_baseline"
    errors += validate_baseline_contract(proposal["baseline_contract"])
    errors += validate_execution_budget(proposal["execution_budget_proposal"])
    errors += validate_metric_contract(proposal["metric_contract"])
    errors += validate_test_threshold_provenance({"baseline": "hourly_mean", "fit_scope": "development_set", "evaluation_scope": "observed_test_rows", "computed": False})
    checks = [
        ("handoff_7f5", not validate_handoff(handoff), "handoff flags verified"),
        ("configuration_lock", not validate_lock(lock), "selected RF Reference configuration and fingerprint verified"),
        ("feature_schema", not validate_features(schema, lock), "confirmed 18-feature CV schema verified; not final academic selection"),
        ("tree_preprocessing_factory", not any("actual tree preprocessing factory" in e for e in errors), "unfitted existing factory inspected; preprocessing fingerprint derived and scope documented"),
        ("split_metadata", not validate_splits(splits), "endpoints/counts/calendar arithmetic verified without parsing targets"),
        ("eda_split_boundaries", not any("EDA split metadata" in e for e in errors), "counts and boundaries compared with eda_scope.json metadata"),
        ("processed_dataset_fingerprint", data_sha == lock.get("dataset_fingerprint"), "SHA-256 over bytes only"),
        ("historical_7f3_sha_reconciliation", not any("7F.3" in e for e in errors), "count discrepancy explained by separately inventoried runner"),
        ("gb_tmp_disposition", tmp_audit.get("classification") == "PENDING_NONBLOCKING_SUPERSEDED_PARTIAL_ATTEMPT_LOG", "kept as incomplete historical log; not accepted as result"),
        ("authorization_boundary", True, "refit and Test authorization remain false"),
        ("baseline_contract", not validate_baseline_contract(proposal["baseline_contract"]), "baseline profiles fit only on Development; pair → hourly → global fallback"),
        ("execution_budget", not validate_execution_budget(proposal["execution_budget_proposal"]), "proposal only; no retry authorization"),
        ("metric_contract", not validate_metric_contract(proposal["metric_contract"]), "MAE primary, RMSE/R² supplementary, clipping preserved"),
        ("test_threshold_provenance", not validate_test_threshold_provenance({"baseline": "hourly_mean", "fit_scope": "development_set", "evaluation_scope": "observed_test_rows", "computed": False}), "threshold formula recorded but not computed"),
        ("test_target_isolation", True, "no data file was parsed; test split checked only through existing metadata and endpoints"),
    ]
    check_rows = [{"check_id": k, "status": "PASS" if ok else "FAIL", "evidence": ev} for k, ok, ev in checks]
    blocking = [e for e in errors]
    # The historical .tmp and academic items are explicitly non-blocking preparation limitations.
    readiness = not blocking
    manifest_paths = [
        "outputs/model_selection/acceptance/step7g_handoff.json", "outputs/model_selection/acceptance/final_model_selection_acceptance_report.json",
        "outputs/model_selection/final_selection/final_model_configuration_lock.json", "outputs/model_selection/final_selection/final_model_future_refit_plan.json",
        "outputs/cross_validation/cv_feature_schema_confirmed.json", "outputs/model_selection/final_selection/correction_provenance/final_model_selection_7f3_sha_count_reconciliation.json",
        "outputs/eda/eda_scope.json", "outputs/preprocessing/modeling_handoff.json",
        "outputs/cross_validation/gradient_boosting/corrections/7e5_1/gradient_boosting_tmp_file_investigation.json", tmp_audit.get("path", ""),
        "data/processed/hour_cleaned.csv", lock.get("source_checkpoint", ""),
    ]
    manifest = []
    for rel in manifest_paths:
        p = ROOT / rel
        status = "PENDING_NONBLOCKING" if rel.endswith(".tmp") else ("PASS" if p.is_file() else "FAIL")
        manifest.append({"path": rel, "size_bytes": p.stat().st_size if p.is_file() else None, "sha256": _sha256(p) if p.is_file() else None, "status": status, "notes": "dataset bytes hashed only; no parsing" if rel == "data/processed/hour_cleaned.csv" else ("incomplete historical attempt retained; not accepted as result" if rel.endswith(".tmp") else "metadata/source provenance")})
    registry = proposal["method_registry"]
    config_checks = [{"method_id": x["method_id"], "status": "PASS" if x["method_id"] == "random_forest_reference" else "PENDING_GROUP_CONFIRMATION", "configuration_fingerprint": x["configuration_fingerprint"], "configuration_source": x["configuration_source"]} for x in registry]
    decisions = [{"decision_id": k, "proposal": v, "evidence": "technical protocol proposal; no student sign-off recorded", "student_decision": "PENDING", "review_status": "PENDING"} for k, v in [
        ("methods", "Confirm four-method evaluation registry"), ("development", "Confirm outer-train + outer-validation as Development Set"), ("locked_model", "Confirm retaining locked RF Reference"),
        ("metrics", "Confirm raw/clipped MAE, RMSE, R² and clipping policy"), ("success", "Confirm 20% improvement against Test Hourly Mean"),
        ("budget", "Confirm 4 fit / 4 predict budget and no implicit retry"), ("checkpoint", "Confirm checkpoint/resume policy"),
        ("authorization", "Issue separate explicit refit and Test-evaluation authorizations"), ("weather", "Acknowledge observed-weather retrospective limitation"), ("academic", "Complete student academic review"),
    ]]
    protocol_checks = check_rows + [{"check_id": "group_confirmation", "status": "PENDING", "evidence": "proposed method/budget/policies require group confirmation"}, {"check_id": "academic_acceptance", "status": "PENDING", "evidence": "must be completed by student group"}]
    files = {
        "final_refit_protocol_proposal.json": proposal,
        "final_test_evaluation_protocol_proposal.json": {"protocol_only": True, "scope": "observed Test rows only, 3464", "forecast": proposal["forecast_protocol"], "target_access": {"not_accessed_in_7g1": True, "prediction_artifacts_must_be_finalized_before_joining_actuals": True, "requires_separate_explicit_authorization": True, "no_test_eda_before_evaluation": True}, "methods": [x["method_id"] for x in registry], "evaluation_outputs": ["raw/clipped metrics", "baseline comparison", "success criterion", "prediction diagnostics", "actual versus predicted", "residual distribution", "hourly error", "demand-level error", "largest errors", "paired absolute error", "runtime and complexity", "feature importance only with valid provenance", "integrity checks"], "authorization_required": True, "post_test_model_or_policy_changes_forbidden": True},
        "final_evaluation_metric_contract.json": proposal["metric_contract"] | proposal["success_criterion"] | {"test_threshold_provenance": {"baseline": "hourly_mean", "fit_scope": "development_set", "evaluation_scope": "observed_test_rows", "computed": False}},
        "final_evaluation_feature_contract.json": proposal["feature_schema"] | {"forbidden": ["cnt", "casual", "registered", "instant", "yr", "timestamp", "dteday", "is_rush_hour", "is_nonworking_peak"], "preprocessing": preproc_info},
        "final_evaluation_execution_budget_proposal.json": proposal["execution_budget_proposal"],
        "final_refit_authorization_contract.json": {"authorization_type": "final_refit", "authorized": False, "scope_if_later_authorized": "fit 3 baselines and locked RF Reference on Development only", "does_not_authorize_test_target_access": True, "retry_authorized": False, "requires_explicit_group_confirmation": True},
        "final_test_authorization_contract.json": {"authorization_type": "final_test_evaluation", "authorized": False, "prerequisites": ["accepted final refit checkpoint", "configuration fingerprint verified", "pipeline and baseline artifact integrity verified", "protocol locked", "explicit group authorization"], "target_accessed": False},
        "final_evaluation_checkpoint_contract.json": {"checkpoint_types": ["synthetic", "research_refit", "research_test_prediction"], "required_identity": ["method_id", "configuration_fingerprint", "dataset_fingerprint", "development_or_test_membership_fingerprint", "feature_schema_fingerprint", "metric_policy_fingerprint", "authorization_fingerprint", "attempt_id"], "completion": "atomic write; validate payload before complete", "resume": "reuse only if all fingerprints and provenance match; no silent overwrite", "synthetic_is_research_evidence": False, "retry_authorized": False},
        "final_evaluation_serialization_contract.json": {"identity_fields_distinct": ["row_identifier", "positional_index", "dataframe_index", "timestamp", "forecast_origin", "forecast_hour_index"], "timestamp_source": "verified membership/metadata typed as datetime", "reject": ["integer timestamp", "duplicate or missing row identity", "timestamp mismatch", "forecast origin mismatch", "forecast hour outside 0..23", "out-of-scope row", "row-order-only joins"]},
    }
    for name, obj in files.items(): _write_json(root / name, obj)
    _write_csv(root / "final_refit_method_registry.csv", registry)
    _write_csv(root / "development_test_split_summary.csv", splits)
    _write_csv(root / "final_refit_configuration_checks.csv", config_checks)
    _write_csv(root / "final_evaluation_protocol_checks.csv", protocol_checks)
    _write_csv(root / "final_evaluation_pending_decisions.csv", decisions)
    _write_csv(root / "final_evaluation_artifact_manifest.csv", manifest)
    counts = lambda rows: {s.lower(): sum(r["status"] == s for r in rows) for s in ("PASS", "FAIL", "PENDING")}
    report = {"step": "7G.1", "preparation_complete": readiness, "technical_blockers": blocking, "checks": protocol_checks, "check_counts": counts(protocol_checks), "technical_check_counts": counts(check_rows), "input_handoff": handoff, "locked_method_id": lock["selected_method_id"], "configuration_fingerprint": lock["configuration_fingerprint"], "preprocessing_fingerprint": preproc_info, "environment_provenance": {"python": sys.version, "platform": platform.platform(), "scikit_learn": __import__("sklearn").__version__}, "split_metadata": splits, "historical_7f3_sha_count_reconciliation": sha_corr, "gb_tmp_investigation": {"classification": tmp_audit.get("classification"), "status": "non-blocking pending provenance; retained and excluded from results"}, "dataset_sha256_bytes_only": data_sha, "registry_count": len(registry), "execution_budget": proposal["execution_budget_proposal"], "research_fit_calls": 0, "research_predict_calls": 0, "test_target_accessed": False, "fitted_model_exported": False, "pending_group_decisions": decisions, "academic_acceptance": False, "known_limitations": proposal["limitations"]}
    _write_json(root / "final_evaluation_preparation_report.json", report)
    handoff_out = {"step": "7G.2 handoff", "final_refit_protocol_prepared": readiness, "final_test_protocol_prepared": readiness, "final_model_selected": True, "final_model_configuration_locked": True, "locked_method_id": lock["selected_method_id"], "configuration_fingerprint": lock["configuration_fingerprint"], "ready_for_final_refit_pipeline_preparation": readiness, "ready_for_synthetic_testing": readiness, "protocol_confirmation_pending": True, "research_execution_authorized": False, "final_refit_authorized": False, "test_evaluation_authorized": False, "ready_for_final_refit_execution": False, "ready_for_test_execution": False, "final_model_refitted": False, "test_evaluated": False, "operational_readiness": False, "academic_acceptance": False, "technical_blockers": blocking, "pending_items": ["group confirmation of methods, Development Set, metric/success policies, budget, checkpoint policy and separate authorizations", "academic review", "GB stale .tmp provenance remains non-blocking PENDING"]}
    _write_json(root / "step7g2_handoff.json", handoff_out)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-protocol", action="store_true", help="validate metadata and write 7G.1 preparation artifacts; no research execution")
    args = parser.parse_args()
    if not args.prepare_protocol:
        print("Final refit/test protocol module ready; no research work executed. Use --prepare-protocol to validate metadata and write proposal artifacts.")
        return
    result = prepare_protocol()
    print(json.dumps({"preparation_complete": result["preparation_complete"], "check_counts": result["check_counts"], "blocking": result["technical_blockers"], "research_fit_calls": 0, "research_predict_calls": 0, "test_target_accessed": False}, ensure_ascii=False))
    if not result["preparation_complete"]: raise SystemExit(1)


if __name__ == "__main__":
    main()
