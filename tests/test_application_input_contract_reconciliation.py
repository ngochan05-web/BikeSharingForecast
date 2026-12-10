from __future__ import annotations

import copy

import pytest

from src import application_input_contract_reconciliation as recon


def evidence_fixture():
    raw = list(recon.RAW)
    derived = list(recon.DERIVED)
    config_fp = "a" * 64
    prep_fp = "b" * 64
    schema_fp = "c" * 64
    model_sha = "d" * 64
    return {
        "lock": {"selected_method_id": "random_forest_reference", "reference_or_tuned": "reference",
                 "configuration_fingerprint": config_fp, "preprocessing_strategy": "tree: OHE + numeric/binary passthrough",
                 "feature_schema_fingerprint": schema_fp, "raw_feature_schema": raw,
                 "engineered_feature_schema": derived, "clipping_policy": "max(0, raw_prediction)"},
        "cv_schema": {"raw_input_features": raw, "derived_features": derived,
                      "candidate_features": raw + derived, "feature_groups": copy.deepcopy(recon.GROUPS),
                      "day_period_rule": {"night": "00-05", "morning": "06-11", "afternoon": "12-17", "evening": "18-23"}},
        "legacy": {"required_input_features": raw, "input_feature_types": {**{x:"int64" for x in raw[:7]}, **{x:"float64" for x in raw[7:]}},
                   "engineered_features": list(recon.HISTORICAL_DERIVED), "contract_version":"1.0",
                   "continuous_features": {x:"finite normalized source value; no physical-unit conversion asserted" for x in ["temp","atemp","hum","windspeed"]}},
        "refit_protocol": {"configuration_fingerprint":config_fp,"feature_schema_fingerprint":schema_fp,"preprocessing_fingerprint":prep_fp},
        "sidecar": {"method_id":"random_forest_reference","configuration_fingerprint":config_fp,
                    "feature_schema_fingerprint":schema_fp,"preprocessing_fingerprint":prep_fp,"model_sha256":model_sha},
        "step8_handoff": {"locked_model":{"method_id":"random_forest_reference","configuration_fingerprint":config_fp},
                          "preprocessing_fingerprint":prep_fp,"model_artifact":{"sha256":model_sha},
                          "input_contract":{"raw_schema":[],"feature_engineering_contract":recon.SOURCES["cv_schema"],
                                            "validation_contract":recon.SOURCES["legacy_input_contract"],
                                            "preprocessing_strategy":"tree: OHE + numeric/binary passthrough","prediction_policy":None}},
        "preprocessing_diagnostic": {"method_id":"random_forest_reference","transformed_feature_count":"114",
            "n_features_in":"114","matrix_type":"csr_matrix","matrix_dtype":"float64",
            "encoder_handle_unknown":"ignore","fitted_state_verified":"True"},
        "transformed_feature_names": [{"transformed_feature_name":f"feature_{i}"} for i in range(114)],
        "application_input_contract":{"categorical_integer_domains":{"season":[1,4],"mnth":[1,12],"hr":[0,23],
            "holiday":[0,1],"weekday":[0,6],"workingday":[0,1],"weathersit":[1,4]},
            "continuous_features": {x:"finite normalized source value; no physical-unit conversion asserted" for x in ["temp","atemp","hum","windspeed"]}},
        "source_hashes": {v:"e"*64 for v in recon.SOURCES.values()},
        "final_acceptance_model_sha256":model_sha,"step9a_model_sha256":model_sha,
    }


def test_valid_canonical_input_contract_distinguishes_raw_parent_and_transformed():
    result = recon.reconcile_evidence(evidence_fixture())
    contract = result["canonical_contract"]
    assert result["failures"] == []
    assert contract["input_schema"]["raw_input_count"] == 11
    assert contract["feature_engineering_schema"]["parent_feature_count"] == 18
    assert contract["fitted_preprocessing_schema"]["transformed_feature_count"] == 114
    assert contract["fitted_preprocessing_schema"]["transformed_feature_count"] != contract["input_schema"]["raw_input_count"]


def test_missing_canonical_evidence_fails_closed():
    evidence = evidence_fixture()
    evidence["sidecar"]["preprocessing_fingerprint"] = None
    result = recon.reconcile_evidence(evidence)
    assert result["canonical_contract"] is None
    assert "preprocessing_fingerprint_chain" in result["failures"]


@pytest.mark.parametrize("field,value", [
    ("selected_method_id", "random_forest_tuned"),
    ("configuration_fingerprint", "wrong"),
    ("feature_schema_fingerprint", "wrong"),
])
def test_incorrect_model_or_fingerprint_is_rejected(field, value):
    evidence = evidence_fixture()
    evidence["lock"][field] = value
    result = recon.reconcile_evidence(evidence)
    assert result["canonical_contract"] is None
    assert result["failures"]


def test_incorrect_preprocessing_fingerprint_is_rejected():
    evidence = evidence_fixture()
    evidence["sidecar"]["preprocessing_fingerprint"] = "wrong"
    result = recon.reconcile_evidence(evidence)
    assert "preprocessing_fingerprint_chain" in result["failures"]


@pytest.mark.parametrize("mutation", ["wrong_order", "missing", "unexpected"])
def test_raw_schema_order_missing_and_unexpected_fields_are_rejected(mutation):
    evidence = evidence_fixture()
    if mutation == "wrong_order":
        evidence["lock"]["raw_feature_schema"] = list(reversed(recon.RAW))
    elif mutation == "missing":
        evidence["cv_schema"]["raw_input_features"] = recon.RAW[:-1]
    else:
        evidence["legacy"]["required_input_features"] = recon.RAW + ["cnt"]
    result = recon.reconcile_evidence(evidence)
    assert "ordered_raw_schema_authority" in result["failures"]


def test_raw_feature_dtype_mismatch_is_rejected():
    evidence = evidence_fixture()
    evidence["legacy"]["input_feature_types"]["hr"] = "float64"
    assert "raw_feature_data_types" in recon.reconcile_evidence(evidence)["failures"]


def test_historical_20_candidate_contract_is_not_confused_with_confirmed_cv18():
    evidence = evidence_fixture()
    result = recon.reconcile_evidence(evidence)
    assert "historical_contract_classified_as_20_candidate_schema" not in result["failures"]
    assert evidence["legacy"]["engineered_features"] == recon.HISTORICAL_DERIVED
    assert evidence["cv_schema"]["candidate_features"] == recon.RAW + recon.DERIVED
    assert evidence["legacy"]["engineered_features"] != recon.DERIVED


def test_parent_feature_group_or_transformed_count_mismatch_fails():
    evidence = evidence_fixture()
    evidence["cv_schema"]["feature_groups"]["binary"].remove("holiday")
    result = recon.reconcile_evidence(evidence)
    assert "feature_groups_partition_parent_schema" in result["failures"]
    evidence = evidence_fixture()
    evidence["preprocessing_diagnostic"]["transformed_feature_count"] = "113"
    result = recon.reconcile_evidence(evidence)
    assert "fitted_preprocessing_metadata" in result["failures"]


def test_invalid_domains_and_conflicting_authoritative_sources_fail():
    evidence = evidence_fixture()
    evidence["application_input_contract"]["categorical_integer_domains"]["hr"] = [1, 24]
    assert "categorical_domains_have_saved_contract_evidence" in recon.reconcile_evidence(evidence)["failures"]
    evidence = evidence_fixture()
    evidence["refit_protocol"]["feature_schema_fingerprint"] = "conflict"
    assert "feature_schema_fingerprint_chain" in recon.reconcile_evidence(evidence)["failures"]


def test_handoff_reconciliation_is_supplemental_and_preserves_source():
    evidence = evidence_fixture()
    before = copy.deepcopy(evidence["step8_handoff"])
    result = recon.reconcile_evidence(evidence)
    assert result["canonical_contract"] is not None
    assert evidence["step8_handoff"] == before
    evidence["step8_handoff"]["input_contract"]["prediction_policy"] = "wrong-policy"
    assert "step8_handoff_incompleteness_reconciled_by_references" in recon.reconcile_evidence(evidence)["failures"]


def test_blocking_pending_prevents_readiness_and_authorization_stays_out_of_contract():
    evidence = evidence_fixture()
    evidence["lock"]["engineered_feature_schema"] = ["bad"]
    result = recon.reconcile_evidence(evidence)
    readiness = result["canonical_contract"] is not None and not result["failures"]
    assert not readiness
    evidence = evidence_fixture()
    contract = recon.reconcile_evidence(evidence)["canonical_contract"]
    assert contract["authorization_state"]["model_deserialization_authorized"] is False
    assert contract["authorization_state"]["prediction_authorized"] is False
    assert contract["authorization_state"]["academic_acceptance"] is False
    assert contract["authorization_state"]["operational_readiness"] is False


def test_no_automatic_deserialization_prediction_or_dataset_access_code():
    source = (recon.ROOT / "src/application_input_contract_reconciliation.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "import joblib" not in lowered
    assert "import pickle" not in lowered
    assert ".predict(" not in lowered
    assert "read_csv(" not in lowered


def test_strict_json_rejects_nonfinite_values():
    with pytest.raises(ValueError):
        recon.strict_json_bytes({"bad": float("nan")})


def test_decision_summary_does_not_confirm_group_or_authorization_choices():
    rows = [
        {"decision_id":"DEC01","topic":"UI language","status":"student_confirmation_required","confirmed":"False","student_decision":"","student_reviewer":"","rationale":""},
        {"decision_id":"DEC12","topic":"Model loading","status":"authorization_required_in_later_step","confirmed":"False","student_decision":"","student_reviewer":"","rationale":""},
        {"decision_id":"DEC17","topic":"Input schema discrepancy","status":"technical_review_required","confirmed":"False","student_decision":"","student_reviewer":"","rationale":""},
    ]
    summary = recon.summarize_decisions(rows)
    assert [row["decision_id"] for row in summary["pending_student_or_later_authorization_decisions"]] == ["DEC01", "DEC12"]
    assert summary["technical_decisions_reconciled_in_this_step"][0]["decision_id"] == "DEC17"
    assert all(not row["student_decision"] and not row["student_reviewer"] and not row["rationale"] for row in rows)
