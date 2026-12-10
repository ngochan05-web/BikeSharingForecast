import json

from src import error_analysis_acceptance as acceptance


def valid_handoff():
    value = dict(acceptance.HANDOFF_FLAGS)
    value.update({
        "ready_for_error_analysis_final_acceptance": True,
        "step8_technical_acceptance": False,
        "research_fit_authorized": False,
        "research_predict_authorized": False,
        "research_dataset_access_authorized": False,
        "metadata_only_access_authorized": False,
        "research_model_deserialization_authorized": False,
        "model_selection_reopened": False,
        "test_evaluation_reopened": False,
        "academic_acceptance": False,
        "operational_readiness": False,
    })
    return value


def valid_importance():
    raw = [f"raw_{index}" for index in range(11)]
    derived = [f"derived_{index}" for index in range(7)]
    schema = {"raw_feature_count": 11, "raw_features": raw,
              "engineered_feature_count": 7, "engineered_features": derived,
              "parent_feature_count": 18, "transformed_feature_count": 114}
    report = {"model": {"method_id": "random_forest_reference"}, "feature_schema": schema}
    verification = {"model_deserialization_count": 0}
    mapping = [{"transformed_feature_name": f"t{index}", "parent_feature": f"p{index % 18}"}
               for index in range(114)]
    importance = [dict(row) for row in mapping]
    return report, verification, mapping, importance


def test_valid_step8f_handoff_passes():
    assert acceptance.valid_step8f_handoff(valid_handoff())


def test_invalid_or_incomplete_handoff_fails():
    handoff = valid_handoff()
    handoff["limitations_and_practical_applications_complete"] = False
    assert not acceptance.valid_step8f_handoff(handoff)


def test_handoff_does_not_authorize_research_execution():
    handoff = valid_handoff()
    handoff["research_predict_authorized"] = True
    assert not acceptance.valid_step8f_handoff(handoff)


def test_handoff_keeps_academic_and_operational_acceptance_false():
    handoff = valid_handoff()
    handoff["academic_acceptance"] = True
    assert not acceptance.valid_step8f_handoff(handoff)
    handoff["academic_acceptance"] = False
    handoff["operational_readiness"] = True
    assert not acceptance.valid_step8f_handoff(handoff)


def test_zero_execution_scope_passes():
    assert acceptance.valid_8f_scope({"research_fit": 0, "research_predict": 0,
                                      "model_deserialization": 0, "dataset_access": 0})


def test_nonzero_execution_scope_fails():
    assert not acceptance.valid_8f_scope({"research_fit": 0, "research_predict": 1,
                                          "model_deserialization": 0, "dataset_access": 0})


def test_closed_metadata_authorization_passes():
    assert acceptance.valid_metadata_access_closure({
        "authorization_status": "CLOSED_AFTER_COMPLETION", "authorization_closed_after_run": True,
        "target_columns_materialized": 0, "research_fit_count": 0, "research_predict_count": 0})


def test_open_metadata_authorization_fails():
    record = {"authorization_status": "AUTHORIZED", "authorization_closed_after_run": False,
              "target_columns_materialized": 0, "research_fit_count": 0, "research_predict_count": 0}
    assert not acceptance.valid_metadata_access_closure(record)


def test_canonical_metric_sources_agree_within_tolerance():
    assert acceptance.metric_sources_agree([{"mae": 5.0, "r2": 0.3},
                                            {"mae": 5.0 + 1e-11, "r2": 0.3}], 1e-10)


def test_canonical_metric_mismatch_is_detected():
    assert not acceptance.metric_sources_agree([{"mae": 5.0}, {"mae": 5.01}], 1e-10)


def test_nonfinite_canonical_metric_is_rejected():
    assert not acceptance.metric_sources_agree([{"mae": float("inf")}])


def test_residual_sign_convention_is_actual_minus_prediction():
    assert acceptance.validate_residual_sign(actual=12, prediction=15, residual=-3)
    assert not acceptance.validate_residual_sign(actual=12, prediction=15, residual=3)


def test_test_membership_counts_pass():
    assert acceptance.valid_test_scope(3464, 13856, 40, True)


def test_incorrect_test_membership_is_detected():
    assert not acceptance.valid_test_scope(3463, 13852, 40, True)


def test_final_refit_importance_provenance_passes_without_loading_model():
    report, verification, _, _ = valid_importance()
    assert acceptance.valid_importance_provenance(report, verification)


def test_importance_from_wrong_model_is_rejected():
    report, verification, _, _ = valid_importance()
    report["model"]["method_id"] = "random_forest_tuned"
    assert not acceptance.valid_importance_provenance(report, verification)


def test_nonzero_model_deserialization_invalidates_importance_provenance():
    report, verification, _, _ = valid_importance()
    verification["model_deserialization_count"] = 1
    assert not acceptance.valid_importance_provenance(report, verification)


def test_feature_mapping_and_importance_align():
    _, _, mapping, importance = valid_importance()
    assert acceptance.valid_feature_mapping(mapping, importance)


def test_duplicate_or_misaligned_feature_mapping_is_rejected():
    _, _, mapping, importance = valid_importance()
    importance[0]["transformed_feature_name"] = "different"
    assert not acceptance.valid_feature_mapping(mapping, importance)


def test_supported_claim_requires_source_and_qualification():
    claim = {"claim_text": "Observed test MAE is lower than the saved baseline.",
             "source_artifact": "report.json", "qualification": "One historical test period.",
             "verification_status": "VERIFIED"}
    assert acceptance.valid_claims([claim])


def test_unsupported_or_unqualified_claim_is_rejected():
    claim = {"claim_text": "The model has 100% accuracy.", "source_artifact": "report.json",
             "qualification": "", "verification_status": "VERIFIED"}
    assert not acceptance.valid_claims([claim])


def test_objective_statuses_accept_bounded_outcomes():
    rows = [{"achievement_status": state} for state in
            (["ACHIEVED"] * 3 + ["PARTIALLY_ACHIEVED"] * 3 + ["NOT_EVALUATED"] * 2)]
    assert acceptance.valid_objective_statuses(rows)


def test_invalid_objective_status_is_rejected():
    rows = [{"achievement_status": "ACHIEVED"} for _ in range(7)] + [{"achievement_status": "PASS"}]
    assert not acceptance.valid_objective_statuses(rows)


def test_objectives_map_to_step1_core_and_labeled_extensions():
    rows = acceptance._objective_reconciliation(acceptance.ROOT)
    problem_definition = (acceptance.ROOT / "docs/problem_definition.md").read_text(encoding="utf-8")
    assert acceptance.valid_objective_alignment(rows, problem_definition)
    by_id = {row["objective_id"]: row for row in rows}
    assert by_id["OBJ01"]["problem_definition_reference"] == "Bước 1 §3, mục tiêu 1"
    assert by_id["OBJ08"]["scope_classification"] == "GEOGRAPHIC_EXTENSION"
    assert by_id["OBJ07"]["status"] == "NOT_EVALUATED"
    assert "giữ nguyên" in by_id["OBJ07"]["alignment_note"]


def test_visual_evidence_must_be_pass_status():
    assert acceptance.valid_visual_evidence("PASS_REUSED_7G6_FULL_SIZE_REVIEW")
    assert not acceptance.valid_visual_evidence("PENDING")


def test_notebook_execution_evidence_is_checked_without_rerunning():
    evidence = {"code_cells_succeeded": 26, "code_cells_failed": 0,
                "old_41_cell_source_prefix_preserved": True}
    assert acceptance.valid_notebook_evidence(58, 26, 0, evidence)
    assert not acceptance.valid_notebook_evidence(58, 26, 1, evidence)


def test_historical_pending_issue_set_is_preserved_exactly():
    expected = {"historical_step7_digest_gap", "gradient_boosting_temporary_log_provenance",
                "dataset_fresh_sha_not_reverified"}
    assert acceptance.valid_pending_issue_set(expected, expected)
    assert not acceptance.valid_pending_issue_set(expected - {"dataset_fresh_sha_not_reverified"}, expected)


def test_nonblocking_pending_does_not_prevent_readiness():
    assert acceptance.readiness([{"status": "PASS", "blocking": True},
                                 {"status": "PENDING", "blocking": False}])


def test_blocking_pending_or_failure_prevents_readiness():
    assert not acceptance.readiness([{"status": "PENDING", "blocking": True}])
    assert not acceptance.readiness([{"status": "FAIL", "blocking": True}])


def test_strict_json_rejects_nan_and_serializes_finite_content():
    encoded = acceptance.strict_json_bytes({"academic_acceptance": False, "value": 1.25})
    assert json.loads(encoded.decode("utf-8"))["academic_acceptance"] is False
    try:
        acceptance.strict_json_bytes({"bad": float("nan")})
    except ValueError:
        pass
    else:
        raise AssertionError("strict JSON must reject NaN")


def test_module_import_does_not_run_research_execution():
    assert not hasattr(acceptance, "fit")
    assert not hasattr(acceptance, "predict")
    assert "joblib" not in acceptance.__dict__
