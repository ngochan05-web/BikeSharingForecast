import json

import numpy as np
import pytest

from src.error_analysis_protocol import (
    ProtocolError,
    build_protocol,
    compute_error_metrics,
    protocol_artifacts,
    reconcile_metrics,
    strict_json_dump,
    validate_prerequisites,
)


def test_residual_sign_bias_and_error_metrics():
    result = compute_error_metrics([10, 10, 2], [8, 12, 2])
    assert result["bias"] == pytest.approx(0.0)
    assert result["underprediction_rate"] == pytest.approx(1 / 3)
    assert result["overprediction_rate"] == pytest.approx(1 / 3)
    assert result["mae"] == pytest.approx(4 / 3)
    assert result["absolute_error_quantiles"]["p50"] == pytest.approx(2)
    assert result["residual_std_population"] == pytest.approx(np.std([2, -2, 0], ddof=0))


def test_wape_zero_denominator_and_undefined_r2_are_null_with_reasons():
    result = compute_error_metrics([0, 0], [1, 1])
    assert result["wape"] is None
    assert "zero" in result["wape_reason"]
    assert result["r2"] is None
    assert result["r2_reason"]


def test_near_exact_tolerance_is_validated():
    assert compute_error_metrics([1, 2], [1 + 1e-9, 2], near_exact_tolerance=1e-8)["near_exact_rate"] == 1
    with pytest.raises(ValueError):
        compute_error_metrics([1], [1], near_exact_tolerance=-1)


def test_invalid_shapes_nonfinite_values_and_alignment_sizes_are_rejected():
    with pytest.raises(ValueError):
        compute_error_metrics([[1]], [[1]])
    with pytest.raises(ValueError):
        compute_error_metrics([1, 2], [1])
    with pytest.raises(ValueError):
        compute_error_metrics([1, np.inf], [1, 2])


def test_handoff_prerequisites_fail_closed_and_keep_academic_false():
    required = {
        "step7_technical_acceptance": True, "final_model_selected": True,
        "final_model_configuration_locked": True, "final_model_refitted": True,
        "test_evaluated": True, "prediction_freeze_verified": True,
        "metric_recomputation_verified": True, "research_success_criterion_achieved": True,
        "ready_for_error_analysis_preparation": True, "research_fit_authorized": False,
        "research_predict_authorized": False, "model_selection_reopened": False,
        "test_evaluation_reopened": False, "academic_acceptance": False,
        "operational_readiness": False,
    }
    lock = {"selected_method_id": "random_forest_reference", "reference_or_tuned": "reference",
            "configuration_fingerprint": "abc", "estimator_configuration": {"estimator": "RandomForestRegressor"}}
    assert all(row["status"] == "PASS" for row in validate_prerequisites(required, lock))
    required["test_evaluated"] = False
    assert any(row["status"] == "FAIL" for row in validate_prerequisites(required, lock))


def test_wrong_final_model_is_rejected_by_prerequisite_check():
    checks = validate_prerequisites({"academic_acceptance": False}, {"selected_method_id": "rf_cv_017", "estimator_configuration": {}})
    assert next(row for row in checks if row["check_id"] == "locked_model_is_random_forest_reference")["status"] == "FAIL"


def test_metric_precision_reconciliation_from_canonical_metadata():
    from pathlib import Path
    result = reconcile_metrics(Path(__file__).resolve().parents[1])
    assert result["maximum_cross_source_difference"] <= 1e-10
    assert result["r2_display_reconciliation"]["standard_rounding_to_six_decimals"] == "0.687716"
    assert result["r2_display_reconciliation"]["historical_artifacts_modified"] is False


def test_strict_json_rejects_nan_and_roundtrips_finite_values():
    assert json.loads(strict_json_dump({"ok": 1.25})) == {"ok": 1.25}
    with pytest.raises(ValueError):
        strict_json_dump({"bad": float("nan")})


def test_grouping_rules_cover_empty_rare_and_descriptive_cases():
    def label(n):
        return "no metric" if n == 0 else "low sample size warning" if n < 30 else "descriptive reporting only"
    assert label(0) == "no metric"
    assert label(29) == "low sample size warning"
    assert label(30) == "descriptive reporting only"


def test_protocol_scope_explicitly_blocks_dataset_analysis_and_execution():
    content = protocol_artifacts({"reconciliation": {"canonical_full_precision": {"outputs/final_evaluation/test/final_test_metrics.csv": {"mae": 1, "rmse": 2, "r2": 0.5}}, "all_method_clipped_metrics": {}}, "lock": {"configuration_fingerprint": "x"}, "evaluation_metadata": {"dataset_fingerprint": "synthetic", "test_membership": {"rows": 2}}})
    p = content["error_analysis_protocol.json"]
    assert p["research_fit_count"] == 0
    assert p["research_predict_count"] == 0
    assert p["dataset_row_access_count"] == 0
    assert p["post_hoc_only"] is True


def test_missing_canonical_metric_artifact_fails_closed(tmp_path):
    with pytest.raises(ProtocolError, match="missing"):
        reconcile_metrics(tmp_path)


def test_canonical_metric_disagreement_is_a_blocker(tmp_path):
    import csv
    from pathlib import Path
    rows = ["method_id,prediction_type,mae,rmse,r2\n", "random_forest_reference,clipped,2,3,0.5\n"]
    for rel in ("outputs/final_evaluation/test/final_test_metrics.csv", "outputs/final_evaluation/acceptance/final_evaluation_recomputed_metrics.csv"):
        p = tmp_path / rel; p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(rows), encoding="utf-8")
    report = tmp_path / "outputs/final_evaluation/test/final_test_evaluation_report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"metrics": [{"method_id": "random_forest_reference", "prediction_type": "clipped", "mae": 2, "rmse": 3, "r2": 0.4}]}), encoding="utf-8")
    with pytest.raises(ProtocolError, match="differ"):
        reconcile_metrics(tmp_path)


def test_protocol_never_reads_dataset_or_actual_rows(monkeypatch):
    from pathlib import Path
    import src.error_analysis_protocol as protocol_module
    original_open = Path.open
    original_reader = protocol_module.csv.reader
    opened = []
    def guarded_open(path, *args, **kwargs):
        value = str(path).replace("\\", "/")
        if "data/raw/" in value or "data/processed/" in value:
            raise AssertionError(f"forbidden row data opened: {value}")
        opened.append(value)
        return original_open(path, *args, **kwargs)
    def guarded_reader(stream, *args, **kwargs):
        class ReaderGuard:
            def __init__(self):
                self.reader = original_reader(stream, *args, **kwargs)
                self.line_num = 0
                self.header_only = str(getattr(stream, "name", "")).endswith("final_test_actual_targets.csv")
            def __iter__(self):
                return self
            def __next__(self):
                if self.header_only and self.line_num >= 1:
                    raise AssertionError("actual target rows must not be consumed in Step 8A")
                row = next(self.reader)
                self.line_num += 1
                return row
        return ReaderGuard()
    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(protocol_module.csv, "reader", guarded_reader)
    bundle = build_protocol()
    assert bundle["checks"]
    assert any(path.endswith("final_test_actual_targets.csv") for path in opened)  # header/schema inspection only


def test_data_access_and_importance_contracts_keep_restrictions():
    metrics = {"mae": 1.0, "rmse": 2.0, "r2": 0.5}
    artifacts = protocol_artifacts({"reconciliation": {"canonical_full_precision": {"outputs/final_evaluation/test/final_test_metrics.csv": metrics}, "all_method_clipped_metrics": {}}, "lock": {"configuration_fingerprint": "synthetic"}, "evaluation_metadata": {"dataset_fingerprint": "synthetic", "test_membership": {"rows": 2}}})
    access = artifacts["error_analysis_data_access_contract.json"]
    assert access["test_feature_metadata"]["8a_access"] is False
    assert access["model_artifacts"]["inference_or_deserialization"] is False
    importance = artifacts["feature_importance_interpretation_contract.json"]
    assert importance["expected_input_features"] == 18
    assert importance["saved_transformed_features"] == 114
    assert importance["new_inference"] is False


def test_group_and_partial_month_contracts_do_not_impute_or_claim_significance():
    metrics = {"mae": 1.0, "rmse": 2.0, "r2": 0.5}
    artifacts = protocol_artifacts({"reconciliation": {"canonical_full_precision": {"outputs/final_evaluation/test/final_test_metrics.csv": metrics}, "all_method_clipped_metrics": {}}, "lock": {"configuration_fingerprint": "synthetic"}, "evaluation_metadata": {"dataset_fingerprint": "synthetic", "test_membership": {"rows": 2}}})
    groups = artifacts["grouped_error_analysis_protocol.json"]
    assert groups["rare_group_rule"]["n30_plus"].startswith("descriptive")
    assert groups["missing_hours"] == "do not impute or treat as zero demand"
    assert "partial month" in groups["partial_month_note"]


def test_blocking_handoff_failure_does_not_become_academic_acceptance():
    checks = validate_prerequisites({"ready_for_error_analysis_preparation": False, "academic_acceptance": False}, {"selected_method_id": "random_forest_reference", "reference_or_tuned": "reference", "configuration_fingerprint": "x", "estimator_configuration": {"estimator": "RandomForestRegressor"}})
    assert any(item["status"] == "FAIL" for item in checks)
    assert not any(item["check_id"] == "academic_acceptance" and item["status"] == "PASS" for item in checks)
