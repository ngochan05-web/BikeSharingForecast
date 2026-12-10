from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from src.final_model_selection import select_verified_outer_validation_candidate
from src.final_model_selection_reporting import reconcile_7f3_hash_counts


POLICY = {
    "primary_metric": "clipped MAE ascending",
    "secondary_metric": "clipped RMSE ascending",
    "tertiary_metric": "clipped R2 descending when defined",
    "numeric_tolerance": {"rtol": 1e-10, "atol": 1e-10},
}


def candidates(*values: tuple[str, float, float, float | None]) -> list[dict]:
    return [
        {"method_id": name, "clipped_mae": mae, "clipped_rmse": rmse,
         "clipped_r2": r2, "complete": True, "eligible": True}
        for name, mae, rmse, r2 in values
    ]


def choose(rows: list[dict]) -> dict:
    return select_verified_outer_validation_candidate(
        rows, expected_method_ids=[row["method_id"] for row in rows], policy=POLICY
    )


def test_primary_mae_wins_without_considering_supplemental_fields():
    result = choose(candidates(("b", 2.0, 99.0, -4.0), ("a", 2.1, 1.0, 1.0)))
    assert result["selected_method_id"] == "b"
    assert len(result["stages"]) == 1


def test_rmse_breaks_mae_tie_within_numeric_tolerance():
    result = choose(candidates(("mae_worse_rmse", 1.0 + 5e-11, 2.0, 0.5), ("best", 1.0, 1.0, 0.1)))
    assert result["selected_method_id"] == "best"
    assert [item["metric"] for item in result["stages"]] == ["clipped_mae", "clipped_rmse"]


def test_r2_breaks_mae_and_rmse_ties():
    result = choose(candidates(("lower_r2", 1.0, 2.0, 0.2), ("higher_r2", 1.0, 2.0, 0.8)))
    assert result["selected_method_id"] == "higher_r2"
    assert [item["metric"] for item in result["stages"]] == ["clipped_mae", "clipped_rmse", "clipped_r2"]


def test_remaining_three_metric_tie_requires_group_review():
    result = choose(candidates(("z", 1.0, 2.0, 0.4), ("a", 1.0, 2.0, 0.4)))
    assert result["decision_status"] == "group_review_required"
    assert result["selected_method_id"] is None
    assert result["remaining_tied_method_ids"] == ["a", "z"]


def test_defined_r2_precedes_undefined_r2_after_mae_rmse_ties():
    result = choose(candidates(("undefined", 1.0, 2.0, None), ("defined", 1.0, 2.0, -0.5)))
    assert result["selected_method_id"] == "defined"


def test_two_undefined_r2_values_remain_unresolved():
    result = choose(candidates(("one", 1.0, 2.0, None), ("two", 1.0, 2.0, None)))
    assert result["decision_status"] == "group_review_required"


def test_selection_is_independent_of_row_order():
    rows = candidates(("second", 1.2, 2.0, 0.2), ("winner", 0.9, 4.0, -0.2), ("third", 1.5, 1.0, 0.9))
    assert choose(rows)["selected_method_id"] == choose(list(reversed(rows)))["selected_method_id"] == "winner"


def test_missing_candidate_is_rejected():
    rows = candidates(("one", 1.0, 2.0, 0.5))
    with pytest.raises(ValueError, match="complete unique"):
        select_verified_outer_validation_candidate(rows, expected_method_ids=["one", "two"], policy=POLICY)


def test_duplicate_candidate_is_rejected():
    rows = candidates(("one", 1.0, 2.0, 0.5), ("one", 1.1, 2.0, 0.5))
    with pytest.raises(ValueError, match="complete unique"):
        select_verified_outer_validation_candidate(rows, expected_method_ids=["one", "two"], policy=POLICY)


@pytest.mark.parametrize("field,value", [("eligible", False), ("complete", False)])
def test_ineligible_or_incomplete_candidate_is_rejected(field, value):
    rows = candidates(("one", 1.0, 2.0, 0.5))
    rows[0][field] = value
    with pytest.raises(ValueError, match="Incomplete or ineligible"):
        choose(rows)


@pytest.mark.parametrize("key,value", [("primary_metric", "RMSE"), ("secondary_metric", "R2"), ("tertiary_metric", "MAE")])
def test_unconfirmed_selection_policy_is_rejected(key, value):
    policy = {**POLICY, key: value}
    with pytest.raises(ValueError, match="Unsupported"):
        select_verified_outer_validation_candidate(candidates(("one", 1.0, 2.0, 0.5)), expected_method_ids=["one"], policy=policy)


@pytest.mark.parametrize("metric,value", [("clipped_mae", -1.0), ("clipped_rmse", -1.0), ("clipped_mae", float("nan")), ("clipped_rmse", float("inf")), ("clipped_r2", float("nan")), ("clipped_r2", float("inf"))])
def test_invalid_metric_values_are_rejected(metric, value):
    row = candidates(("one", 1.0, 2.0, 0.5))[0]
    row[metric] = value
    with pytest.raises(ValueError):
        choose([row])


@pytest.mark.parametrize("tolerances", [{"rtol": -1e-10, "atol": 0}, {"rtol": 0}, {"rtol": 0, "atol": -1}])
def test_invalid_numeric_tolerance_is_rejected(tolerances):
    with pytest.raises(ValueError):
        select_verified_outer_validation_candidate(candidates(("one", 1.0, 2.0, 0.5)), expected_method_ids=["one"], policy={**POLICY, "numeric_tolerance": tolerances})


def test_unresolved_tie_does_not_sort_by_method_id():
    result = choose(candidates(("alpha", 1.0, 2.0, 0.5), ("beta", 1.0, 2.0, 0.5)))
    assert result["selected_method_id"] is None
    assert result["used_cv_sd_runtime_complexity_or_method_id"] is False


def test_selection_result_is_strict_json_serializable():
    result = choose(candidates(("only", 1.0, 2.0, None)))
    assert json.loads(json.dumps(result, allow_nan=False))["selected_method_id"] == "only"


def test_reporting_module_has_no_estimator_fit_or_predict_call_sites():
    source = Path("src/final_model_selection_reporting.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"fit", "predict"}]
    assert calls == []


def test_default_entrypoint_is_status_only(capsys):
    from src.final_model_selection_reporting import main
    assert main([]) == 0
    assert "not available" in capsys.readouterr().out


def test_7f3_hash_count_issue_is_reconciled_without_editing_source_snapshots():
    before = Path("outputs/verification/final_model_selection_7f3_protected_sha256_before.json")
    after = Path("outputs/verification/final_model_selection_7f3_protected_sha256_after.json")
    result = reconcile_7f3_hash_counts(before, after)
    assert result["classification"] == "reporting_metadata_count_error"
    assert result["unique_path_count"] == result["after_group_sum"] == 1048
    assert result["duplicate_path_count"] == 0
    assert result["historical_after_unexpected_modified_count"] == 0
    assert result["historical_after_missing_count"] == 0
