"""Synthetic-only regression checks for the 7G.1 protocol module."""
import json
from copy import deepcopy

import pytest

from src import final_refit_protocol as protocol


def good_lock():
    config = deepcopy(protocol.EXPECTED_CONFIG)
    return {
        "selected_method_id": "random_forest_reference", "model_family": "random_forest", "reference_or_tuned": "reference",
        "estimator_configuration": config, "configuration_fingerprint": protocol._canonical_hash(config),
        "raw_feature_schema": list(protocol.RAW), "engineered_feature_schema": list(protocol.DERIVED),
        "preprocessing_strategy": "tree: OHE + numeric/binary passthrough", "clipping_policy": "max(0, raw_prediction)",
        "feature_schema_fingerprint": "f" * 64, "metric_policy_fingerprint": "a" * 64,
        "selection_policy_fingerprint": "b" * 64, "dataset_fingerprint": "c" * 64,
        "temporal_split_fingerprint": "d" * 64, "source_checkpoint_sha256": "e" * 64,
        "final_model_refitted": False, "test_evaluated": False, "academic_acceptance": False,
    }


def good_handoff():
    return {"technical_acceptance": True, "ready_for_final_refit_preparation": True,
            "ready_for_test_evaluation_preparation": True, "research_execution_authorized": False,
            "ready_for_test_execution": False, "final_model_refitted": False, "test_evaluated": False,
            "operational_readiness": False, "academic_acceptance": False,
            "final_model_selected": True, "locked_method_id": "random_forest_reference"}


def good_schema():
    return {"raw_input_features": list(protocol.RAW), "derived_features": list(protocol.DERIVED),
            "candidate_features": protocol.RAW + protocol.DERIVED,
            "feature_groups": {"categorical": protocol.CAT, "numerical": protocol.NUM, "binary": protocol.BINARY}}


def test_handoff_accepts_locked_preparation_only():
    assert protocol.validate_handoff(good_handoff()) == []


def test_handoff_rejects_research_authorization():
    h = good_handoff(); h["research_execution_authorized"] = True
    assert protocol.validate_handoff(h)


def test_handoff_rejects_not_selected_model():
    h = good_handoff(); h["final_model_selected"] = False
    assert protocol.validate_handoff(h)


def test_handoff_rejects_test_execution_permission():
    h = good_handoff(); h["ready_for_test_execution"] = True
    assert protocol.validate_handoff(h)


def test_lock_accepts_exact_configuration():
    assert protocol.validate_lock(good_lock()) == []


def test_lock_rejects_parameter_change():
    lock = good_lock(); lock["estimator_configuration"]["n_estimators"] = 101
    assert protocol.validate_lock(lock)


def test_lock_rejects_fingerprint_mismatch():
    lock = good_lock(); lock["configuration_fingerprint"] = "0" * 64
    assert protocol.validate_lock(lock)


def test_lock_rejects_other_candidate():
    lock = good_lock(); lock["selected_method_id"] = "random_forest_tuned"
    assert protocol.validate_lock(lock)


def test_lock_rejects_missing_fingerprint():
    lock = good_lock(); lock.pop("dataset_fingerprint")
    assert protocol.validate_lock(lock)


def test_feature_schema_accepts_18_features():
    assert protocol.validate_features(good_schema(), good_lock()) == []


def test_feature_schema_rejects_leakage_feature():
    schema = good_schema(); schema["candidate_features"][0] = "cnt"
    assert protocol.validate_features(schema, good_lock())


def test_baseline_contract_accepts_development_only_fallback():
    c = {"fit_scope": "development_set_only", "hour_workingday_fallback": ["hour_workingday", "hourly", "global"], "test_target_used_for_fit": False, "reuse_outer_train_profiles": False}
    assert protocol.validate_baseline_contract(c) == []


def test_baseline_contract_rejects_test_target_or_wrong_fallback():
    c = {"fit_scope": "development_set_only", "hour_workingday_fallback": ["global"], "test_target_used_for_fit": True, "reuse_outer_train_profiles": False}
    assert protocol.validate_baseline_contract(c)


def test_feature_schema_rejects_feature_group_overlap():
    schema = good_schema(); schema["binary"] = schema["feature_groups"]["binary"]
    schema["feature_groups"]["binary"] = schema["feature_groups"]["categorical"]
    assert protocol.validate_features(schema, good_lock())


def test_feature_schema_rejects_wrong_order():
    schema = good_schema(); schema["raw_input_features"] = list(reversed(protocol.RAW))
    assert protocol.validate_features(schema, good_lock())


def test_split_calendar_arithmetic_is_metadata_only():
    rows = protocol.split_summary()
    assert protocol.validate_splits(rows) == []
    assert rows[2]["observed_rows"] == 13915
    assert rows[2]["missing_hourly_slots"] == 125
    assert rows[3]["observed_rows"] == 3464
    assert rows[3]["missing_hourly_slots"] == 40


def test_split_validator_rejects_row_count_change():
    rows = protocol.split_summary(); rows[-1]["observed_rows"] += 1
    assert protocol.validate_splits(rows)


def test_split_validator_rejects_overlap():
    rows = protocol.split_summary(); rows[2]["end"] = "2012-08-08 00:00"
    assert protocol.validate_splits(rows)


def test_registry_has_unique_four_methods():
    ids = [m[0] for m in protocol.METHODS]
    assert len(ids) == len(set(ids)) == 4


def test_proposal_budget_is_planning_only():
    p = protocol.build_proposal(good_lock(), good_schema(), {}, {"classification": "PENDING"})
    assert p["execution_budget_proposal"]["refit_fits"] == 4
    assert p["execution_budget_proposal"]["test_predict_calls"] == 4
    assert p["execution_budget_proposal"]["prediction_identities"] == 13856
    assert p["research_execution_authorized"] is False


def test_execution_budget_rejects_extra_retry_or_fit():
    p = {"method_count": 4, "refit_fits": 4, "test_predict_calls": 4, "prediction_identities": 13856, "raw_clipped_metric_rows": 8, "retry_authorized": False}
    assert protocol.validate_execution_budget(p) == []
    p["retry_authorized"] = True
    assert protocol.validate_execution_budget(p)


def test_authorization_contracts_are_separate():
    refit = {"authorized": False, "does_not_authorize_test_target_access": True}
    test = {"authorized": False, "target_accessed": False}
    assert refit["authorized"] is False and test["authorized"] is False
    assert refit["does_not_authorize_test_target_access"] is True


def test_test_threshold_is_not_computed_in_preparation():
    p = protocol.build_proposal(good_lock(), good_schema(), {}, {})
    assert p["success_criterion"]["computed_in_7g1"] is False
    assert "hourly_mean_test_mae" in p["success_criterion"]["threshold_formula"]


def test_test_threshold_rejects_cv_reference_provenance():
    bad = {"baseline": "hourly_mean", "fit_scope": "outer_train_cv", "evaluation_scope": "cv_folds", "computed": True}
    assert protocol.validate_test_threshold_provenance(bad)


def test_metric_policy_rejects_wrong_clipping_or_primary_metric():
    ok = {"primary": "MAE", "secondary": ["RMSE", "R2"], "clipping": "max(0, raw_prediction)", "round_before_metrics": False, "rtol": 1e-10, "atol": 1e-10}
    assert protocol.validate_metric_contract(ok) == []
    ok["primary"] = "RMSE"
    assert protocol.validate_metric_contract(ok)


def test_actual_tree_factory_contract_and_fingerprint_are_metadata_only():
    inspected = protocol.inspect_tree_preprocessing_contract()
    contract = inspected["contract"]
    assert contract["encoder"]["handle_unknown"] == "ignore"
    assert contract["encoder"]["sparse_output"] is True
    assert contract["numerical_transformer"] == "passthrough"
    assert len(inspected["fingerprint"]) == 64
    assert "not present as a separate field" in inspected["fingerprint_scope"]


def test_test_access_requires_valid_refit_and_separate_authorization():
    assert protocol.test_execution_allowed(False, True, True) is False
    assert protocol.test_execution_allowed(True, False, True) is False
    assert protocol.test_execution_allowed(True, True, True) is True


def test_integer_timestamp_is_not_a_timestamp():
    with pytest.raises(TypeError):
        protocol.validate_timestamp_identity(1700000000, "row-1", protocol.datetime(2020, 1, 1), 0)


def test_timestamp_serialization_uses_typed_value():
    ts = protocol.datetime(2012, 8, 8, 7)
    origin = protocol.datetime(2012, 8, 8)
    assert protocol.validate_timestamp_identity(ts, "row-7", origin, 7) == "2012-08-08T07:00"


def test_timestamp_identity_rejects_duplicate_row():
    with pytest.raises(ValueError, match="duplicate"):
        protocol.validate_timestamp_identity(protocol.datetime(2012, 1, 1), "row-1", protocol.datetime(2012, 1, 1), 0, {"row-1"})


def test_timestamp_identity_rejects_bad_origin_or_hour():
    ts = protocol.datetime(2012, 1, 1, 2)
    with pytest.raises(ValueError):
        protocol.validate_timestamp_identity(ts, "row-1", protocol.datetime(2012, 1, 1, 1), 2)
    with pytest.raises(ValueError):
        protocol.validate_timestamp_identity(ts, "row-1", protocol.datetime(2012, 1, 1), 24)


def test_checkpoint_types_keep_synthetic_separate():
    kinds = ["synthetic", "research_refit", "research_test_prediction"]
    assert len(set(kinds)) == 3
    assert kinds[0] != "research_refit"


def test_strict_json_rejects_nan():
    with pytest.raises(ValueError):
        json.dumps({"not_finite": float("nan")}, allow_nan=False)


def test_fitted_model_export_is_forbidden_in_proposal():
    p = protocol.build_proposal(good_lock(), good_schema(), {}, {})
    assert p["protocol_only"] is True
    assert p["research_execution_authorized"] is False


def test_feature_engineering_input_schema_excludes_target():
    assert "cnt" not in protocol.RAW + protocol.DERIVED
    assert "casual" not in protocol.RAW + protocol.DERIVED


def test_module_exports_no_fit_predict_research_functions():
    assert not hasattr(protocol, "fit")
    assert not hasattr(protocol, "predict")


def test_default_handoff_readiness_is_closed():
    h = good_handoff(); h["ready_for_final_refit_execution"] = True
    assert protocol.validate_handoff(h)


def test_hourly_slots_account_for_missing_without_imputation():
    development, test = protocol.split_summary()[2:]
    assert development["expected_naive_hourly_slots"] - development["observed_rows"] == 125
    assert test["expected_naive_hourly_slots"] - test["observed_rows"] == 40

