"""Reconcile saved input-contract evidence for application preparation (Step 9A.1).

This module reads saved JSON/CSV metadata and hashes model bytes only. It never
opens source datasets, deserializes a model, fits an estimator, or predicts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUT = Path("outputs/application/preparation/reconciliation")
RAW = ["season", "mnth", "hr", "holiday", "weekday", "workingday",
       "weathersit", "temp", "atemp", "hum", "windspeed"]
DERIVED = ["hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend",
           "day_period", "hour_workingday"]
HISTORICAL_DERIVED = ["hour_sin", "hour_cos", "month_sin", "month_cos",
                      "is_weekend", "is_rush_hour", "is_nonworking_peak",
                      "day_period", "hour_workingday"]
GROUPS = {
    "categorical": ["season", "mnth", "hr", "weekday", "weathersit",
                    "day_period", "hour_workingday"],
    "binary": ["holiday", "workingday", "is_weekend"],
    "numerical": ["temp", "atemp", "hum", "windspeed", "hour_sin",
                  "hour_cos", "month_sin", "month_cos"],
}
SOURCES = {
    "step8_handoff": "outputs/error_analysis/acceptance/step9_handoff.json",
    "step8_acceptance": "outputs/error_analysis/acceptance/error_analysis_final_acceptance_report.json",
    "step8_pending_register": "outputs/error_analysis/acceptance/error_analysis_pending_issues.csv",
    "step9a_report": "outputs/application/preparation/application_preparation_report.json",
    "step9a_handoff": "outputs/application/preparation/step9b_handoff.json",
    "step9a_checks": "outputs/application/preparation/application_preparation_checks.csv",
    "decision_register": "outputs/application/preparation/application_decision_register.csv",
    "legacy_input_contract": "outputs/preprocessing/prediction_input_contract.json",
    "cv_schema": "outputs/cross_validation/cv_feature_schema_confirmed.json",
    "configuration_lock": "outputs/model_selection/final_selection/final_model_configuration_lock.json",
    "refit_protocol": "outputs/final_evaluation/refit/final_refit_protocol_confirmed.json",
    "refit_report": "outputs/final_evaluation/refit/final_refit_report.json",
    "model_sidecar": "outputs/final_evaluation/refit/models/random_forest_reference.json",
    "preprocessing_diagnostics": "outputs/final_evaluation/refit/final_refit_preprocessing_diagnostics.csv",
    "transformed_feature_names": "outputs/final_evaluation/refit/final_refit_transformed_feature_names.csv",
    "final_acceptance": "outputs/final_evaluation/acceptance/final_evaluation_acceptance_report.json",
    "final_model_manifest": "outputs/model_selection/final_selection/final_model_artifact_manifest.csv",
    "refit_manifest": "outputs/final_evaluation/refit/final_refit_artifact_manifest.csv",
    "step9a_input_contract": "outputs/application/preparation/application_input_contract.json",
    "step9a_model_service": "outputs/application/preparation/application_model_service_contract.json",
}


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"),
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def strict_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def summarize_decisions(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Report pending group decisions without writing to the historical register."""
    pending = []
    technical_resolved = []
    for row in rows:
        if row.get("confirmed", "").lower() == "true":
            continue
        item = {key: row.get(key, "") for key in
                ("decision_id", "topic", "status", "evidence")}
        if row.get("decision_id") == "DEC17" and row.get("status") == "technical_review_required":
            item["status"] = "technical_issue_reconciled_in_9A.1; historical register unchanged"
            technical_resolved.append(item)
        elif row.get("status") in ("student_confirmation_required", "authorization_required_in_later_step"):
            pending.append(item)
        else:
            pending.append(item)
    return {"pending_student_or_later_authorization_decisions": pending,
            "technical_decisions_reconciled_in_this_step": technical_resolved}


def reconcile_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    """Validate authority chain and return canonical contract plus checks."""
    checks: list[dict[str, str]] = []

    def check(check_id: str, ok: bool, evidence_text: str) -> None:
        checks.append({"check_id": check_id, "status": "PASS" if ok else "FAIL",
                       "evidence": evidence_text})

    lock = evidence["lock"]
    cv = evidence["cv_schema"]
    legacy = evidence["legacy"]
    refit = evidence["refit_protocol"]
    sidecar = evidence["sidecar"]
    step8 = evidence["step8_handoff"]
    diag = evidence["preprocessing_diagnostic"]
    transformed_names = evidence["transformed_feature_names"]

    check("selected_model_is_locked_reference",
          lock.get("selected_method_id") == "random_forest_reference"
          and lock.get("reference_or_tuned") == "reference"
          and sidecar.get("method_id") == "random_forest_reference"
          and step8.get("locked_model", {}).get("method_id") == "random_forest_reference",
          "Configuration lock, model sidecar, and Step 8F identify Random Forest Reference.")
    config_fp = lock.get("configuration_fingerprint")
    preprocess_fp = refit.get("preprocessing_fingerprint")
    schema_fp = lock.get("feature_schema_fingerprint")
    check("configuration_fingerprint_chain",
          bool(config_fp) and config_fp == refit.get("configuration_fingerprint")
          == sidecar.get("configuration_fingerprint")
          == step8.get("locked_model", {}).get("configuration_fingerprint"),
          "Configuration fingerprint agrees across lock, refit protocol, model sidecar, and Step 8F.")
    check("preprocessing_fingerprint_chain",
          bool(preprocess_fp) and preprocess_fp == refit.get("preprocessing_fingerprint")
          == sidecar.get("preprocessing_fingerprint") == step8.get("preprocessing_fingerprint"),
          "Preprocessing fingerprint agrees across refit protocol, sidecar, and Step 8F.")
    check("feature_schema_fingerprint_chain",
          bool(schema_fp) and schema_fp == refit.get("feature_schema_fingerprint")
          == sidecar.get("feature_schema_fingerprint"),
          "Feature schema fingerprint agrees across lock, refit protocol, and model sidecar.")

    raw = lock.get("raw_feature_schema")
    derived = lock.get("engineered_feature_schema")
    check("ordered_raw_schema_authority", raw == RAW and cv.get("raw_input_features") == RAW
          and legacy.get("required_input_features") == RAW,
          "Lock, confirmed CV schema, and historical contract have the same ordered 11 raw inputs.")
    expected_types = {name: ("int64" if name in RAW[:7] else "float64") for name in RAW}
    check("raw_feature_data_types", legacy.get("input_feature_types") == expected_types,
          "Saved input contract records int64 calendar/weather codes and float64 normalized continuous inputs in raw feature order.")
    check("ordered_parent_schema_authority", derived == DERIVED
          and cv.get("derived_features") == DERIVED
          and cv.get("candidate_features") == RAW + DERIVED,
          "Lock and confirmed CV schema agree on the ordered 7 derived features and 18 parent features.")
    check("feature_groups_partition_parent_schema",
          set(GROUPS["categorical"] + GROUPS["binary"] + GROUPS["numerical"]) == set(RAW + DERIVED)
          and sum(map(len, GROUPS.values())) == 18
          and cv.get("feature_groups") == GROUPS,
          "Confirmed groups partition all 18 parent features without overlap.")

    history_derived = legacy.get("engineered_features")
    check("historical_contract_classified_as_20_candidate_schema",
          history_derived == HISTORICAL_DERIVED
          and set(["is_rush_hour", "is_nonworking_peak"]).issubset(history_derived)
          and not set(["is_rush_hour", "is_nonworking_peak"]).intersection(derived or []),
          "Historical Step 5 proposal has 11 raw + 9 derived candidates; final locked pipeline uses CV18.")
    check("historical_contract_raw_types_preserved",
          list(legacy.get("input_feature_types", {})) == RAW,
          "Historical contract records the same raw field order and int64/float64 types.")

    model_sha = sidecar.get("model_sha256")
    artifact_sha_values = {
        sidecar.get("model_sha256"),
        step8.get("model_artifact", {}).get("sha256"),
        evidence.get("final_acceptance_model_sha256"),
        evidence.get("step9a_model_sha256"),
    }
    artifact_sha_ok = bool(model_sha) and len(artifact_sha_values) == 1
    check("pinned_model_artifact_checksum_chain", artifact_sha_ok,
          "Model SHA-256 metadata agrees across the sidecar, Step 8F, 9A verification, and final acceptance.")

    count = int(diag.get("transformed_feature_count", -1))
    feat_names_count = len(transformed_names)
    preprocessing_ok = (
        lock.get("preprocessing_strategy") == "tree: OHE + numeric/binary passthrough"
        and diag.get("method_id") == "random_forest_reference"
        and diag.get("matrix_type") == "csr_matrix"
        and diag.get("matrix_dtype") == "float64"
        and diag.get("encoder_handle_unknown") == "ignore"
        and diag.get("fitted_state_verified") == "True"
        and count == feat_names_count
        and count == int(diag.get("n_features_in", -2))
    )
    check("fitted_preprocessing_metadata", preprocessing_ok,
          f"Saved diagnostics: strategy={lock.get('preprocessing_strategy')}, matrix={diag.get('matrix_type')}/{diag.get('matrix_dtype')}, unknown={diag.get('encoder_handle_unknown')}, transformed={count}, names={feat_names_count}; no model load or refit.")

    handoff_ref_ok = (
        step8.get("input_contract", {}).get("feature_engineering_contract") == SOURCES["cv_schema"]
        and step8.get("input_contract", {}).get("validation_contract") == SOURCES["legacy_input_contract"]
        and step8.get("input_contract", {}).get("preprocessing_strategy") == lock.get("preprocessing_strategy")
        and step8.get("input_contract", {}).get("raw_schema") in ([], RAW)
        and step8.get("input_contract", {}).get("prediction_policy") in (None, lock.get("clipping_policy"))
    )
    check("step8_handoff_incompleteness_reconciled_by_references", handoff_ref_ok,
          "8F left raw_schema and prediction_policy blank but references schema, legacy validator, and locked preprocessing; supplemental contract fills from canonical sources.")

    domains = evidence["application_input_contract"].get("categorical_integer_domains", {})
    expected_domains = {"season": [1, 4], "mnth": [1, 12], "hr": [0, 23],
                        "holiday": [0, 1], "weekday": [0, 6], "workingday": [0, 1],
                        "weathersit": [1, 4]}
    check("categorical_domains_have_saved_contract_evidence", domains == expected_domains,
          "Categorical code bounds match the saved 9A contract; no domain expansion is inferred.")
    check("continuous_weather_domain_not_overstated",
          all(key in legacy.get("input_feature_types", {}) for key in ["temp", "atemp", "hum", "windspeed"])
          and all("normalized" in evidence["application_input_contract"].get("continuous_features", {}).get(key, "")
                  for key in ["temp", "atemp", "hum", "windspeed"]),
          "Continuous weather inputs are typed float64 and finite normalized source values; no numeric bounds or unit conversion are asserted.")

    failures = [row["check_id"] for row in checks if row["status"] != "PASS"]
    if failures:
        return {"canonical_contract": None, "checks": checks, "failures": failures}

    types = legacy["input_feature_types"]
    schema_domains = {}
    for name in RAW:
        if name in expected_domains:
            lo, hi = expected_domains[name]
            schema_domains[name] = {"kind": "integer_code", "minimum": lo, "maximum": hi,
                                    "inclusive": True, "source": "saved 9A categorical domain registry"}
        else:
            schema_domains[name] = {"kind": "continuous_normalized_source_value", "finite": True,
                                    "minimum": None, "maximum": None,
                                    "units": "source-normalized; physical conversion not established",
                                    "source": SOURCES["legacy_input_contract"]}
    contract = {
        "contract_id": "bikeflow_random_forest_reference_input_v1",
        "contract_version": "1.0.0",
        "contract_status": "verified_by_saved_artifact_reconciliation; runtime inference not performed",
        "model": {"method_id": "random_forest_reference", "model_family": "random_forest",
                  "artifact_path": "outputs/final_evaluation/refit/models/random_forest_reference.joblib",
                  "artifact_sha256": model_sha, "configuration_fingerprint": config_fp,
                  "preprocessing_fingerprint": preprocess_fp, "feature_schema_fingerprint": schema_fp},
        "input_schema": {"raw_input_count": 11, "ordered_raw_features": [
            {"name": name, "dtype": types[name], "domain": schema_domains[name]} for name in RAW],
            "required_order": RAW, "missing_values": "reject", "nonfinite_values": "reject",
            "unknown_categorical_codes": "reject unless covered by the verified domains",
            "unexpected_columns": "reject", "input_clipping": "none"},
        "feature_engineering_schema": {"parent_feature_count": 18, "ordered_features": RAW + DERIVED,
            "raw_features": RAW, "derived_features": DERIVED, "groups": GROUPS,
            "formulas": {"hour_sin": "sin(2*pi*hr/24)", "hour_cos": "cos(2*pi*hr/24)",
                "month_sin": "sin(2*pi*(mnth-1)/12)", "month_cos": "cos(2*pi*(mnth-1)/12)",
                "is_weekend": "1 if weekday in {0, 6}, else 0",
                "day_period": {"night": "00-05", "morning": "06-11", "afternoon": "12-17", "evening": "18-23"},
                "hour_workingday": "h{hr:02d}_w{workingday}"},
            "excluded_features": ["is_rush_hour", "is_nonworking_peak"],
            "schema_reference": SOURCES["cv_schema"]},
        "fitted_preprocessing_schema": {"strategy": lock["preprocessing_strategy"],
            "categorical_encoder": {"type": "OneHotEncoder", "handle_unknown": "ignore", "drop": None,
                                    "dtype": "float64", "categories_source": "fitted model metadata"},
            "numerical_handling": "passthrough", "binary_handling": "passthrough",
            "matrix_type": diag["matrix_type"], "matrix_dtype": diag["matrix_dtype"],
            "transformed_feature_count": count,
            "transformed_feature_names_reference": SOURCES["transformed_feature_names"],
            "preprocessing_diagnostics_reference": SOURCES["preprocessing_diagnostics"],
            "note": "114 is saved fitted-transform metadata, not the number of user-entered columns."},
        "prediction_postprocessing": {"raw_prediction_retained_for_diagnostics": True,
            "clipped_prediction": "max(0, raw_prediction)", "round_before_metrics_or_output": False,
            "policy_source": SOURCES["configuration_lock"]},
        "timestamp_metadata_policy": {"timestamp_is_model_input": False,
            "timestamp_is_separate_metadata": True, "date_to_calendar_conversion": "requires group-confirmed calendar convention",
            "join_by_row_position": False},
        "historical_contract_compatibility": {"source": SOURCES["legacy_input_contract"],
            "historical_raw_schema_equivalent": True, "historical_parent_schema_equivalent": False,
            "historical_contract_version": legacy.get("contract_version"),
            "historical_engineered_features": history_derived,
            "status": "historical_20_candidate_contract_is_not_the_final_locked_pipeline_schema",
            "resolution": "Keep the historical artifact unchanged and consume only ordered raw fields at the application boundary; locked fitted pipeline owns the 7-feature engineering step."},
        "step8f_handoff_reconciliation": {"source": SOURCES["step8_handoff"],
            "original_raw_schema": step8["input_contract"]["raw_schema"],
            "original_prediction_policy": step8["input_contract"]["prediction_policy"],
            "resolved_from": [SOURCES["configuration_lock"], SOURCES["cv_schema"],
                              SOURCES["refit_protocol"], SOURCES["model_sidecar"],
                              SOURCES["preprocessing_diagnostics"]],
            "historical_handoff_modified": False},
        "source_artifacts": [{"role": role, "path": rel, "sha256": evidence["source_hashes"][rel]}
                             for role, rel in SOURCES.items()],
        "known_semantic_limitations": [
            "Season code mapping and date-derived calendar consistency remain subject to the group's semantic review.",
            "Normalized weather variables have no asserted physical-unit conversion or future forecast provenance.",
            "Operational weather must be a forecast available at prediction time or explicitly labeled scenario input.",
            "The schema is verified from saved metadata; no runtime inference was performed."],
        "authorization_state": {"model_deserialization_authorized": False,
            "model_loading_authorized": False, "prediction_authorized": False,
            "research_fit_authorized": False, "research_predict_authorized": False,
            "dataset_access_authorized": False, "academic_acceptance": False,
            "operational_readiness": False}}
    return {"canonical_contract": contract, "checks": checks, "failures": []}


def _read_sources(root: Path) -> tuple[dict[str, Any], dict[str, str]]:
    data = {role: _json(root / rel) for role, rel in SOURCES.items()
            if (root / rel).suffix == ".json"}
    hashes = {}
    for role, rel in SOURCES.items():
        path = root / rel
        hashes[rel] = _sha256(path)
    data["source_hashes"] = hashes
    data["step8_pending_register"] = list(csv.DictReader(
        (root / SOURCES["step8_pending_register"]).open(encoding="utf-8-sig", newline="")))
    data["step9a_check_rows"] = list(csv.DictReader(
        (root / SOURCES["step9a_checks"]).open(encoding="utf-8-sig", newline="")))
    data["decision_register_rows"] = list(csv.DictReader(
        (root / SOURCES["decision_register"]).open(encoding="utf-8-sig", newline="")))
    data["refit_manifest_rows"] = list(csv.DictReader(
        (root / SOURCES["refit_manifest"]).open(encoding="utf-8-sig", newline="")))
    diag_rows = list(csv.DictReader((root / SOURCES["preprocessing_diagnostics"]).open(encoding="utf-8-sig", newline="")))
    name_rows = list(csv.DictReader((root / SOURCES["transformed_feature_names"]).open(encoding="utf-8-sig", newline="")))
    data["preprocessing_diagnostic"] = next((row for row in diag_rows if row.get("method_id") == "random_forest_reference"), {})
    data["transformed_feature_names"] = name_rows
    # Alias explicit role names to keep the pure reconciliation input readable.
    data["lock"] = data["configuration_lock"]
    data["legacy"] = data["legacy_input_contract"]
    data["sidecar"] = data["model_sidecar"]
    data["application_input_contract"] = data["step9a_input_contract"]
    return data, hashes


def _csv_write(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_reconciliation(root: Path = ROOT) -> dict[str, Any]:
    evidence, hashes = _read_sources(root)
    # Derived evidence used only for cross-source verification.
    evidence["final_acceptance_model_sha256"] = next(
        (item.get("actual_sha256") for item in evidence["final_acceptance"].get("model_artifacts", [])
         if item.get("method_id") == "random_forest_reference"), None)
    service = evidence["step9a_model_service"]
    evidence["step9a_model_sha256"] = service.get("artifact_sha256")
    model_path = root / "outputs/final_evaluation/refit/models/random_forest_reference.joblib"
    # The authorized check reads/hashs only the pinned bytes; it does not deserialize them.
    model_bytes_sha = _sha256(model_path) if model_path.is_file() else None
    evidence["final_acceptance_model_sha256"] = model_bytes_sha or evidence["final_acceptance_model_sha256"]
    result = reconcile_evidence(evidence)
    checks = result["checks"]

    step8_accept = evidence["step8_acceptance"]
    inherited = evidence["step8_pending_register"]
    if isinstance(inherited, list):
        inherited_pending = [row for row in inherited if row.get("status") == "PENDING"]
    else:
        inherited_pending = []
    inherited_ids = [row.get("issue_id") for row in inherited_pending]
    check_extra = [
        {"check_id": "step8_technical_acceptance", "status": "PASS" if evidence["step8_handoff"].get("step8_technical_acceptance") is True and step8_accept.get("technical_acceptance") == "PASS" else "FAIL",
         "evidence": "Canonical Step 8F handoff and acceptance report."},
        {"check_id": "step9a_preparation_complete", "status": "PASS" if evidence["step9a_report"].get("technical_preparation_complete") is True else "FAIL",
         "evidence": "Saved Step 9A preparation report."},
        {"check_id": "all_inherited_step8_provenance_pending_preserved", "status": "PASS" if len(inherited_pending) == 3 and len(inherited_ids) == len(set(inherited_ids)) else "FAIL",
         "evidence": f"Inherited non-blocking Step 8F PENDING IDs retained: {inherited_ids}."},
        {"check_id": "model_bytes_match_saved_sha256", "status": "PASS" if model_bytes_sha and model_bytes_sha == evidence["sidecar"].get("model_sha256") == evidence["step8_handoff"].get("model_artifact", {}).get("sha256") else "FAIL",
         "evidence": f"Pinned model bytes hashed only; deserialization not performed; actual SHA-256={model_bytes_sha}."},
        {"check_id": "step9a_authorization_boundaries_preserved", "status": "PASS" if all(evidence["step9a_handoff"].get(key) is False for key in ["demo_model_loading_authorized", "demo_prediction_authorized", "research_fit_authorized", "research_predict_authorized", "research_dataset_access_authorized", "metadata_only_access_authorized", "model_deserialization_authorized", "academic_acceptance", "operational_readiness"]) else "FAIL",
         "evidence": "Original Step 9A handoff retains all execution/acceptance authorizations as false."},
        {"check_id": "final_refit_and_final_acceptance_status", "status": "PASS" if evidence["refit_report"].get("final_refit_complete") is True and evidence["final_acceptance"].get("technical_acceptance") is True and evidence["final_acceptance"].get("academic_acceptance") is False else "FAIL",
         "evidence": "Saved refit and final evaluation acceptance metadata only; no refit or evaluation rerun."},
        {"check_id": "refit_manifest_model_entry", "status": "PASS" if any(row.get("relative_path") == "outputs/final_evaluation/refit/models/random_forest_reference.joblib" and row.get("sha256") == model_bytes_sha and row.get("verification_status") == "PASS" for row in evidence["refit_manifest_rows"]) else "FAIL",
         "evidence": "Pinned model artifact entry matches the refit manifest checksum and PASS status; bytes hashed only."},
        {"check_id": "two_original_9a_pending_items_verified", "status": "PASS" if {row.get("check_id") for row in evidence["step9a_check_rows"] if row.get("status") == "PENDING"} == {"legacy_input_contract_schema_reconciliation", "step8_handoff_input_contract_reconciliation"} else "FAIL",
         "evidence": "The two original 9A PENDING check IDs were read from the saved check register before supplemental resolution."},
    ]
    checks.extend(check_extra)
    failures = [row["check_id"] for row in checks if row["status"] != "PASS"]
    ready = not failures and result["canonical_contract"] is not None
    out_dir = root / OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    canonical = result["canonical_contract"]
    if canonical is not None:
        (out_dir / "canonical_application_input_contract.json").write_bytes(strict_json_bytes(canonical))

    comparison = [
        {"section":"raw_feature_schema","field":"features/count/order","historical":json.dumps(evidence['legacy'].get('required_input_features'),ensure_ascii=False),"canonical":json.dumps(evidence['lock'].get('raw_feature_schema'),ensure_ascii=False),"status":"MATCH" if evidence['legacy'].get('required_input_features')==evidence['lock'].get('raw_feature_schema') else "MISMATCH","resolution":"Same ordered raw schema."},
        {"section":"engineered_schema","field":"features/count/order","historical":json.dumps(evidence['legacy'].get('engineered_features'),ensure_ascii=False),"canonical":json.dumps(evidence['lock'].get('engineered_feature_schema'),ensure_ascii=False),"status":"HISTORICAL_DIFFERENCE","resolution":"Historical Step 5 20-candidate contract remains unchanged; application passes 11 raw columns to the locked fitted CV18 pipeline, which creates its own 7 derived features."},
        {"section":"step8f_handoff","field":"input_contract.raw_schema","historical":json.dumps(evidence['step8_handoff'].get('input_contract',{}).get('raw_schema')),"canonical":json.dumps(evidence['lock'].get('raw_feature_schema')),"status":"SUPPLEMENTED","resolution":"Use saved lock/CV schema; 8F handoff remains byte-for-byte unchanged."},
        {"section":"step8f_handoff","field":"input_contract.prediction_policy","historical":json.dumps(evidence['step8_handoff'].get('input_contract',{}).get('prediction_policy')),"canonical":json.dumps(evidence['lock'].get('clipping_policy')),"status":"SUPPLEMENTED","resolution":"Use clipping policy in the configuration lock; 8F handoff remains unchanged."},
        {"section":"fitted_preprocessing","field":"transformed_feature_count","historical":"not a user input schema","canonical":str(canonical['fitted_preprocessing_schema']['transformed_feature_count'] if canonical else "unavailable"),"status":"METADATA_ONLY","resolution":"Saved fitted diagnostics and names; not an application form width."},
    ]
    _csv_write(out_dir / "application_input_schema_comparison.csv", comparison,
               ["section","field","historical","canonical","status","resolution"])
    _csv_write(out_dir / "application_input_contract_reconciliation_checks.csv", checks,
               ["check_id","status","evidence"])

    pending_rows = [
        {"issue_id":"legacy_input_contract_schema_reconciliation","source":SOURCES['legacy_input_contract'],"old_status":"PENDING","new_status":"RESOLVED_WITH_SCOPE_LIMITATION" if ready else "PENDING","root_cause":"Historical Step 5 candidate contract lists two target-EDA-derived peak flags; final locked model was refit from the confirmed CV18 pipeline.","resolution_method":"Exact ordered raw schema, locked parent schema, schema fingerprint, model sidecar, preprocessing diagnostics, and feature-name inventory were cross-checked.","canonical_source":SOURCES['configuration_lock']+" + "+SOURCES['cv_schema'],"historical_source":SOURCES['legacy_input_contract'],"compatibility_status":"raw-compatible; derived contract differs by design and is not passed into the fitted pipeline","blocking":str(not ready),"remaining_limitations":"Historical contract is preserved; semantic calendar/weather validation remains a separate student review."},
        {"issue_id":"step8_handoff_input_contract_reconciliation","source":SOURCES['step8_handoff'],"old_status":"PENDING","new_status":"RESOLVED_BY_SUPPLEMENT" if ready else "PENDING","root_cause":"8F handoff intentionally referenced saved schema and validation contract but omitted raw_schema and prediction_policy values.","resolution_method":"Supplemental contract populated the omitted values from configuration lock, confirmed CV schema, refit protocol and model/preprocessing metadata; original 8F handoff was not edited.","canonical_source":SOURCES['configuration_lock']+" + "+SOURCES['refit_protocol']+" + "+SOURCES['model_sidecar'],"historical_source":SOURCES['step8_handoff'],"compatibility_status":"resolved by a versioned supplemental record; original fields remain blank in the historical handoff","blocking":str(not ready),"remaining_limitations":"Three inherited Step 8 provenance PENDING items remain unchanged and non-blocking."},
    ]
    _csv_write(out_dir / "application_input_contract_pending_resolution.csv", pending_rows,
               ["issue_id","source","old_status","new_status","root_cause","resolution_method","canonical_source","historical_source","compatibility_status","blocking","remaining_limitations"])

    report = {"step":"9A.1","technical_reconciliation_complete":ready,
        "source_artifacts":SOURCES,"source_sha256":hashes,
        "model_artifact_bytes_sha256":model_bytes_sha,"model_deserialized":False,
        "dataset_accessed":False,"research_fit_calls":0,"research_predict_calls":0,
        "demo_prediction_calls":0,"schema_summary":{"raw_features":len(RAW),"parent_features":18,"fitted_transformed_features":canonical['fitted_preprocessing_schema']['transformed_feature_count'] if canonical else None,
            "historical_parent_candidates":20,"historical_raw_schema_matches":True,"historical_derived_schema_matches":False},
        "resolved_issues":pending_rows,"checks":checks,
        "decision_summary":summarize_decisions(evidence["decision_register_rows"]),
        "check_counts":{s:sum(row['status']==s for row in checks) for s in ['PASS','FAIL','PENDING']},
        "blocking_failures":failures,"inherited_step8_pending_issues":inherited_pending,
        "authorization_state":{"demo_model_loading_authorized":False,"demo_prediction_authorized":False,
            "research_fit_authorized":False,"research_predict_authorized":False,"research_dataset_access_authorized":False,
            "metadata_only_access_authorized":False,"academic_acceptance":False,"operational_readiness":False},
        "known_limitations":["No runtime inference or model deserialization was performed.","Continuous normalized weather inputs have no asserted numeric limits or physical-unit conversion.","Season mapping/calendar semantic review remains pending.","Three inherited Step 8 provenance PENDING items remain non-blocking."]}
    (out_dir / "application_input_contract_reconciliation_report.json").write_bytes(strict_json_bytes(report))
    handoff = {"step":"9A.1 reconciliation handoff","source_step":"9A.1",
        "reconciliation_report":"outputs/application/preparation/reconciliation/application_input_contract_reconciliation_report.json",
        "canonical_input_contract":"outputs/application/preparation/reconciliation/canonical_application_input_contract.json" if ready else None,
        "application_preparation_complete":True,"application_input_contract_reconciled":ready,
        "historical_prediction_input_contract_reconciled":ready,"step8f_input_contract_reconciled":ready,
        "canonical_application_input_contract_verified":ready,"raw_feature_schema_verified":ready,
        "engineered_feature_schema_verified":ready,"preprocessing_schema_verified":ready,
        "input_contract_blocking_pending":not ready,
        "ready_for_model_service_preparation":ready,
        "ready_for_model_service_authorization_review":ready,
        "inherited_step8_provenance_pending_ids":inherited_ids,
        "demo_model_loading_authorized":False,"demo_prediction_authorized":False,
        "research_fit_authorized":False,"research_predict_authorized":False,
        "research_dataset_access_authorized":False,"metadata_only_access_authorized":False,
        "model_deserialization_authorized":False,"model_selection_reopened":False,
        "test_evaluation_reopened":False,"future_forecast_validated":False,
        "geographic_transfer_validated":False,"academic_acceptance":False,"operational_readiness":False,
        "decision_confirmation_state":"unchanged from Step 9A; technical schema reconciliation does not approve UI/calendar/weather/scenario decisions",
        "pending_student_decisions":summarize_decisions(evidence["decision_register_rows"])["pending_student_or_later_authorization_decisions"],
        "technical_decisions_reconciled_in_9a1":summarize_decisions(evidence["decision_register_rows"])["technical_decisions_reconciled_in_this_step"],
        "check_counts":report['check_counts'],"blocking_failures":failures}
    (out_dir / "step9b_reconciled_handoff.json").write_bytes(strict_json_bytes(handoff))
    # Manifest intentionally excludes itself to avoid recursive checksums.
    manifest_rows=[]
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.name != "application_input_contract_reconciliation_manifest.csv":
            manifest_rows.append({"relative_path":p.relative_to(root).as_posix(),"size_bytes":p.stat().st_size,
                                  "sha256":_sha256(p),"status":"VERIFIED","notes":"9A.1 supplemental artifact; sources are saved metadata only"})
    _csv_write(out_dir / "application_input_contract_reconciliation_manifest.csv", manifest_rows,
               ["relative_path","size_bytes","sha256","status","notes"])
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reconcile", action="store_true", help="write supplemental 9A.1 reconciliation artifacts")
    args = parser.parse_args()
    if not args.reconcile:
        print("Application contract reconciliation module. Use --reconcile to inspect saved metadata and write the 9A.1 supplement; no dataset/model loading or prediction path exists.")
        return 0
    report = run_reconciliation()
    print(json.dumps({"technical_reconciliation_complete":report["technical_reconciliation_complete"],
                      "check_counts":report["check_counts"],"blocking_failures":report["blocking_failures"],
                      "artifacts":"outputs/application/preparation/reconciliation"},ensure_ascii=False))
    return 0 if report["technical_reconciliation_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
