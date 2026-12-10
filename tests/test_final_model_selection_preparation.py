import ast
import json
from pathlib import Path

import pytest

from src.final_model_selection_preparation import (
    _metric_record,
    calculate_improvement_pct,
    validate_candidate_ids,
    validate_feature_schema_payload,
    validate_fingerprint_values,
    validate_handoff_payload,
    validate_outer_split_metadata,
    RAW,
    DERIVED,
    FINGERPRINT,
)


def test_candidate_registry_accepts_exact_eight_distinct_ids():
    ids = ["global_mean", "hourly_mean", "hour_workingday_mean", "linear_regression_cv", "random_forest_reference", "random_forest_tuned", "gradient_boosting_reference", "gradient_boosting_tuned"]
    validate_candidate_ids(ids, ids)


def test_candidate_registry_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="unique"):
        validate_candidate_ids(["a", "a"])


def test_candidate_registry_rejects_missing_or_extra_ids():
    with pytest.raises(ValueError, match="incomplete"):
        validate_candidate_ids(["a"], ["a", "b"])


def test_improvement_percentage_preserves_negative_improvement():
    assert calculate_improvement_pct(10.0, 12.0) == pytest.approx(-20.0)


def test_improvement_percentage_handles_zero_reference_without_infinity():
    assert calculate_improvement_pct(0.0, 2.0) is None


def test_improvement_rejects_impossible_negative_mae():
    with pytest.raises(ValueError, match="cannot be negative"):
        calculate_improvement_pct(10.0, -1.0)


def test_metric_record_retains_undefined_r2_status_and_null():
    result = _metric_record({"mean_fold_mae": "1", "mean_fold_rmse": "2", "mean_fold_r2": "", "pooled_oof_mae": "1", "pooled_oof_rmse": "2", "pooled_oof_r2": "", "pooled_oof_r2_status": "undefined"})
    assert result["mean_fold_r2"] is None
    assert result["pooled_oof_r2"] is None
    assert result["pooled_oof_r2_status"] == "undefined"


def test_strict_json_writer_rejects_nonfinite_values(tmp_path):
    from src.final_model_selection_preparation import _write_json

    with pytest.raises(ValueError):
        _write_json(tmp_path / "strict.json", {"metric": float("nan")})


def test_policy_does_not_authorize_research_execution():
    handoff = json.loads(Path("outputs/cross_validation/gradient_boosting/acceptance/step7f_handoff.json").read_text(encoding="utf-8"))
    assert handoff["ready_for_final_model_comparison_preparation"] is True
    assert handoff["ready_for_outer_validation_execution"] is False


def test_module_import_source_has_no_research_estimator_fit_or_predict_calls():
    source = Path("src/final_model_selection_preparation.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    called_attributes = {node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
    assert "fit" not in called_attributes
    assert "predict" not in called_attributes


def test_outer_test_contract_is_protective_and_academic_status_stays_false():
    source = Path("src/final_model_selection_preparation.py").read_text(encoding="utf-8")
    assert '"outer_test_protection": True' in source
    assert '"academic_acceptance": False' in source


def test_handoff_rejects_unapproved_research_execution():
    with pytest.raises(ValueError, match="academic or execution lock"):
        validate_handoff_payload({"gradient_boosting_cv_technical_acceptance": True, "ready_for_final_model_comparison_preparation": True, "academic_acceptance": False, "ready_for_outer_validation_execution": True})


def test_fingerprint_mismatch_is_rejected():
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        validate_fingerprint_values(FINGERPRINT, "wrong")


def test_schema_rejects_forbidden_or_duplicate_features():
    schema = {"raw_input_features": RAW, "derived_features": DERIVED, "candidate_features": RAW + DERIVED, "feature_selection_completed": False}
    validate_feature_schema_payload(schema)
    schema["candidate_features"][-1] = "cnt"
    with pytest.raises(ValueError, match="exactly 18"):
        validate_feature_schema_payload(schema)


def test_split_metadata_mismatch_is_rejected():
    regions = {"train": {"row_count": 10437, "start": "2011-01-01", "end": "2012-03-15"}, "validation": {"row_count": 3478, "start": "2012-03-16", "end": "2012-08-07"}, "test": {"row_count": 3464, "start": "2012-08-08", "end": "2012-12-31"}}
    validate_outer_split_metadata(regions)
    regions["validation"]["row_count"] = 1
    with pytest.raises(ValueError, match="count mismatch"):
        validate_outer_split_metadata(regions)
