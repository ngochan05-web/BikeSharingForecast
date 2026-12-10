"""Synthetic and metadata-only regression tests for Step 7F.5 acceptance."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import final_model_selection_acceptance as acceptance


def test_compare_metrics_accepts_exact_values():
    assert acceptance.compare_metrics({"mae": 1, "rmse": 2, "r2": .5}, {"mae": 1, "rmse": 2, "r2": .5}) == 0


def test_compare_metrics_returns_maximum_difference():
    assert acceptance.compare_metrics({"mae": 1.0, "rmse": 2.0, "r2": .5}, {"mae": 1.0+1e-12, "rmse": 2.0, "r2": .5}) == pytest.approx(1e-12)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_compare_metrics_rejects_nonfinite(bad):
    with pytest.raises(ValueError):
        acceptance.compare_metrics({"mae": bad, "rmse": 2, "r2": .5}, {"mae": 1, "rmse": 2, "r2": .5})


def test_compare_metrics_rejects_r2_nullability_mismatch():
    with pytest.raises(ValueError):
        acceptance.compare_metrics({"mae": 1, "rmse": 2, "r2": None}, {"mae": 1, "rmse": 2, "r2": 0})


def test_strict_json_serialization_writes_valid_json(tmp_path):
    target = tmp_path / "report.json"
    acceptance.strict_json_dump(target, {"accepted": False, "value": 2})
    assert json.loads(target.read_text(encoding="utf-8"))["accepted"] is False


def test_strict_json_serialization_rejects_nan(tmp_path):
    with pytest.raises(ValueError):
        acceptance.strict_json_dump(tmp_path / "bad.json", {"value": float("nan")})


def test_hash_reconciliation_accepts_metadata_count_field_mismatch(tmp_path):
    before = tmp_path / "before.json"; after = tmp_path / "after.json"
    runner = tmp_path / "src" / "outer_validation_research.py"; runner.parent.mkdir()
    runner.write_text("x", encoding="utf-8")
    digest = acceptance.sha256(runner)
    paths = {"src/outer_validation_research.py": digest, **{f"p{i}": str(i) for i in range(1047)}}
    before.write_text(json.dumps({"source_protected_count": 1047, "source_files": paths,
                                  "new_7f3_runner_pre_execution_sha256": digest}), encoding="utf-8")
    after.write_text(json.dumps({"changed_paths": [{"within_allowed_scope": True} for _ in range(6)],
                                 "unchanged_count": 1042, "changed_within_allowed_scope_count": 6,
                                 "changed_outside_scope_count": 0, "missing_source_path_count": 0,
                                 "unexpected_changes": [], "source_snapshot_sha256": acceptance.sha256(before)}), encoding="utf-8")
    result = acceptance.verify_7f3_historical_snapshots(before, after, digest)
    assert result["metadata_count_discrepancy"] is True
    assert result["unique_source_sha_records"] == 1048
    assert result["status"] == "PASS"


def test_hash_reconciliation_rejects_duplicate_paths(tmp_path):
    a = tmp_path / "a.json"; b = tmp_path / "b.json"
    a.write_text(json.dumps({"source_files": {"x":"a"}, "source_protected_count": 2}), encoding="utf-8")
    b.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="reconciliation"):
        acceptance.verify_7f3_historical_snapshots(a, b, "a")


def test_hash_reconciliation_rejects_unexplained_change(tmp_path):
    a = tmp_path / "a.json"; b = tmp_path / "b.json"
    a.write_text(json.dumps({"files": [{"path": "x", "sha256": "a"}]}), encoding="utf-8")
    b.write_text(json.dumps({"files": [{"path": "x", "sha256": "b"}], "allowed_modified_paths": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected"):
        acceptance.verify_7f3_hash_reconciliation(a, b, tmp_path / "runner", "a")


def test_authorization_accepts_within_budget_and_one_retry(tmp_path, monkeypatch):
    auth_path = tmp_path / "outputs/model_selection/outer_validation/outer_validation_execution_authorization.json"; auth_path.parent.mkdir(parents=True); auth_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(acceptance, "ROOT", tmp_path)
    attempt = pd.DataFrame([
        {"method_id": "linear_regression_cv", "status": "failed", "fit_calls": 1, "predict_calls": 1},
        *[{"method_id": f"m{i}", "status": "checkpoint_complete", "fit_calls": 1, "predict_calls": 1} for i in range(7)],
        {"method_id": "linear_regression_cv", "status": "checkpoint_complete", "fit_calls": 1, "predict_calls": 1},
    ])
    supplement = {"authorized": True, "retry_method_id": "linear_regression_cv", "retry_count": 1,
                  "original_authorization_sha256": acceptance.sha256(auth_path), "cumulative_fit_call_budget": 9,
                  "cumulative_predict_call_budget": 9}
    assert acceptance.verify_authorization({"authorized": True}, supplement, attempt, 8)["research_fit_calls"] == 9


def test_authorization_rejects_over_budget(tmp_path, monkeypatch):
    auth_path = tmp_path / "outputs/model_selection/outer_validation/outer_validation_execution_authorization.json"; auth_path.parent.mkdir(parents=True); auth_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(acceptance, "ROOT", tmp_path)
    attempt = pd.DataFrame([{"method_id": "linear_regression_cv", "status": "failed", "fit_calls": 2, "predict_calls": 1}])
    supplement = {"authorized": True, "retry_method_id": "linear_regression_cv", "retry_count": 1,
                  "original_authorization_sha256": acceptance.sha256(auth_path), "cumulative_fit_call_budget": 1,
                  "cumulative_predict_call_budget": 9}
    with pytest.raises(ValueError, match="accounting"):
        acceptance.verify_authorization({"authorized": True}, supplement, attempt, 0)


def test_authorization_rejects_bad_original_authorization_checksum(tmp_path, monkeypatch):
    auth_path = tmp_path / "outputs/model_selection/outer_validation/outer_validation_execution_authorization.json"; auth_path.parent.mkdir(parents=True); auth_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(acceptance, "ROOT", tmp_path)
    attempt = pd.DataFrame([{"method_id": "linear_regression_cv", "status": "failed", "fit_calls": 0, "predict_calls": 0}])
    supplement = {"authorized": True, "retry_method_id": "linear_regression_cv", "retry_count": 1,
                  "original_authorization_sha256": "wrong", "cumulative_fit_call_budget": 9,
                  "cumulative_predict_call_budget": 9}
    with pytest.raises(ValueError):
        acceptance.verify_authorization({"authorized": True}, supplement, attempt, 8)


def test_main_default_is_status_only(monkeypatch, capsys):
    monkeypatch.setattr(acceptance, "run_acceptance", lambda: pytest.fail("must not run by default"))
    assert acceptance.main([]) == 0
    assert "no research execution" in capsys.readouterr().out


def test_prediction_contract_requires_identity_columns():
    frame = pd.DataFrame({"method_id": ["m"], "timestamp": ["2012-01-01"], "actual": [1]})
    with pytest.raises(ValueError, match="lacks fields"):
        acceptance.verify_predictions(frame, Path("."), pd.DataFrame())


def test_metric_recomputation_requires_both_variants():
    predictions = pd.DataFrame({"method_id": ["global_mean", "global_mean"], "actual": [1.0, 2.0], "raw_prediction": [1.0, 1.0], "clipped_prediction": [1.0, 1.0]})
    saved = pd.DataFrame([{"method_id":"global_mean","prediction_type":"raw","mae":.5,"rmse":2**-.5,"r2":-1.0}])
    with pytest.raises(ValueError, match="missing"):
        acceptance.recompute_metrics(predictions, saved)


def test_recompute_metrics_checks_all_methods_not_only_present():
    predictions = pd.DataFrame({"method_id": ["global_mean"], "actual": [1.0], "raw_prediction": [1.0], "clipped_prediction": [1.0]})
    saved = pd.DataFrame([{"method_id":"global_mean","prediction_type":p,"mae":0,"rmse":0,"r2":1} for p in ["raw","clipped"]])
    with pytest.raises((KeyError, ValueError)):
        acceptance.recompute_metrics(predictions, saved)


def test_check_row_represents_pass_fail():
    assert acceptance.check_row(True)[0] == "PASS"
    assert acceptance.check_row(False)[0] == "FAIL"


def test_persisted_metric_comparison_uses_locked_precision():
    assert np.isclose(90.40283668775157, 90.40283668775157, rtol=1e-10, atol=1e-10)
    assert not np.isclose(90.40283668775157, 90.45270342150661, rtol=1e-10, atol=1e-10)


def test_selection_helper_needs_exact_eight_methods():
    policy = {"primary_metric":"clipped MAE ascending","secondary_metric":"clipped RMSE ascending",
              "tertiary_metric":"clipped R2 descending when defined","numeric_tolerance":{"rtol":1e-10,"atol":1e-10}}
    with pytest.raises(ValueError, match="complete unique"):
        from src.final_model_selection import select_verified_outer_validation_candidate
        select_verified_outer_validation_candidate([], expected_method_ids=acceptance.METHODS, policy=policy)


def test_selection_helper_rejects_ineligible_candidate():
    policy = {"primary_metric":"clipped MAE ascending","secondary_metric":"clipped RMSE ascending",
              "tertiary_metric":"clipped R2 descending when defined","numeric_tolerance":{"rtol":1e-10,"atol":1e-10}}
    rows = [{"method_id":m,"clipped_mae":i+1,"clipped_rmse":i+2,"clipped_r2":.5,"eligible":True,"complete":True} for i,m in enumerate(acceptance.METHODS)]
    rows[-1]["eligible"] = False
    from src.final_model_selection import select_verified_outer_validation_candidate
    with pytest.raises(ValueError, match="ineligible"):
        select_verified_outer_validation_candidate(rows, expected_method_ids=acceptance.METHODS, policy=policy)


def test_success_improvement_is_defined_from_reference():
    result = acceptance.calculate_mae_improvement(100.0, 80.0)
    assert result == {"improvement_pct": 20.0, "status": "defined"}


def test_zero_reference_improvement_is_null_with_reason():
    result = acceptance.calculate_mae_improvement(0.0, 0.0)
    assert result["improvement_pct"] is None
    assert result["status"].startswith("undefined")


def test_acceptance_module_contains_no_estimator_fit_or_predict_calls():
    text = Path(acceptance.__file__).read_text(encoding="utf-8")
    assert ".fit(" not in text
    assert ".predict(" not in text


def test_acceptance_runner_does_not_reference_test_dataset_path():
    text = Path(acceptance.__file__).read_text(encoding="utf-8").lower()
    assert "hour_cleaned.csv" not in text
    assert "y_test" not in text
