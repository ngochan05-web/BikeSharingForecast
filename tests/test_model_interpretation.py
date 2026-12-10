import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.model_interpretation import FAMILY_GROUPS, read_strict_json, validate_handoffs, validate_importance_frames


FEATURES = ["raw", "derived"]
GROUPS = {"categorical": ["raw"], "numerical": ["derived"], "binary": []}


def frames():
    transformed = pd.DataFrame({
        "transformed_feature_index": [0, 1, 2],
        "transformed_feature_name": ["cat__raw_a", "cat__raw_b", "num__derived"],
        "source_feature": ["raw", "raw", "derived"],
        "importance": [0.2, 0.3, 0.5],
    })
    parents = pd.DataFrame({"source_feature_group": ["raw", "derived"], "importance_sum": [0.5, 0.5]})
    return transformed, parents


def test_importance_frame_reconciles_transformed_and_parent_views():
    t, p = frames()
    result = validate_importance_frames(t, p, FEATURES, GROUPS)
    assert result["transformed_count"] == 3
    assert result["feature_count"] == 2
    assert result["max_parent_reconciliation_difference"] == 0


def test_importance_ranking_is_stable_by_index_for_ties():
    t, p = frames()
    t.loc[0, "importance"] = 0.25
    t.loc[1, "importance"] = 0.25
    p.loc[p.source_feature_group.eq("raw"), "importance_sum"] = 0.5
    result = validate_importance_frames(t, p, FEATURES, GROUPS)
    names = result["transformed"].transformed_feature_name.tolist()
    assert names[1:3] == ["cat__raw_a", "cat__raw_b"]


@pytest.mark.parametrize("column,value", [
    ("transformed_feature_name", "cat__raw_a"),
])
def test_duplicate_transformed_feature_name_rejected(column, value):
    t, p = frames()
    t.loc[1, column] = value
    with pytest.raises(ValueError, match="unique"):
        validate_importance_frames(t, p, FEATURES, GROUPS)


def test_noncontiguous_transformed_index_rejected():
    t, p = frames()
    t.loc[2, "transformed_feature_index"] = 5
    with pytest.raises(ValueError, match="contiguous"):
        validate_importance_frames(t, p, FEATURES, GROUPS)


@pytest.mark.parametrize("bad", [-0.1, np.inf, np.nan])
def test_negative_or_nonfinite_importance_rejected(bad):
    t, p = frames()
    t.loc[0, "importance"] = bad
    with pytest.raises(ValueError, match="finite and non-negative"):
        validate_importance_frames(t, p, FEATURES, GROUPS)


def test_importance_total_mismatch_rejected():
    t, p = frames()
    t.loc[2, "importance"] = 0.4
    p.loc[p.source_feature_group.eq("derived"), "importance_sum"] = 0.4
    with pytest.raises(ValueError, match="total is not 1"):
        validate_importance_frames(t, p, FEATURES, GROUPS)


def test_parent_importance_mismatch_rejected():
    t, p = frames()
    p.loc[p.source_feature_group.eq("raw"), "importance_sum"] = 0.4
    with pytest.raises(ValueError, match="does not reconcile"):
        validate_importance_frames(t, p, FEATURES, GROUPS)


def test_parent_mapping_missing_or_unknown_rejected():
    t, p = frames()
    t.loc[2, "source_feature"] = "other"
    with pytest.raises(ValueError, match="map"):
        validate_importance_frames(t, p, FEATURES, GROUPS)


def test_feature_groups_must_be_exclusive_and_cover_schema():
    t, p = frames()
    bad = {"categorical": ["raw"], "numerical": ["derived", "raw"], "binary": []}
    with pytest.raises(ValueError, match="exclusive"):
        validate_importance_frames(t, p, FEATURES, bad)


def test_family_partition_must_be_exclusive_and_complete():
    t, p = frames()
    bad = {"A": ["raw"], "B": ["derived", "raw"]}
    with pytest.raises(ValueError, match="disjoint"):
        validate_importance_frames(t, p, FEATURES, GROUPS, bad)


def test_family_importance_reconciles():
    t, p = frames()
    result = validate_importance_frames(t, p, FEATURES, GROUPS, {"A": ["raw"], "B": ["derived"]})
    assert result["families"].parent_feature_count.tolist() == [1, 1]
    assert np.isclose(result["families"].grouped_importance.sum(), 1)


def test_prompt_family_groups_cover_18_confirmed_features():
    flat = [x for values in FAMILY_GROUPS.values() for x in values]
    assert len(flat) == 18
    assert len(set(flat)) == 18
    assert "hour_workingday" in FAMILY_GROUPS["Calendar and day type"]


def test_missing_mapping_column_rejected():
    t, p = frames()
    with pytest.raises(ValueError, match="missing columns"):
        validate_importance_frames(t.drop(columns="source_feature"), p, FEATURES, GROUPS)


def test_strict_json_rejects_nan(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"importance": NaN}', encoding="utf-8")
    with pytest.raises(ValueError):
        read_strict_json(path)


def test_step8d_preflight_rejects_wrong_handoff_scope():
    handoff = {
        "residual_analysis_complete": True, "grouped_error_analysis_complete": True,
        "grouped_metric_reconciliation_verified": True, "canonical_final_test_metrics_preserved": True,
        "ready_for_feature_importance_analysis_preparation": True, "feature_importance_analysis_complete": False,
        "research_fit_authorized": False, "research_predict_authorized": False,
        "research_dataset_access_authorized": False, "metadata_only_access_authorized": False,
        "model_selection_reopened": False, "test_evaluation_reopened": False,
        "academic_acceptance": False, "operational_readiness": False,
    }
    step7 = {"technical_acceptance": True, "final_model_selected": True, "final_model_configuration_locked": True,
             "final_model_refitted": True, "test_evaluated": True, "academic_acceptance": False}
    config = {"selected_method_id": "random_forest_reference", "academic_acceptance": False, "dataset_fingerprint": "x",
              "configuration_fingerprint": "cfg", "feature_schema_fingerprint": "schema", "preprocessing_fingerprint": "prep"}
    lock = {"selected_method_id": "random_forest_reference", "dataset_fingerprint": "x",
            "configuration_fingerprint": "cfg", "feature_schema_fingerprint": "schema", "preprocessing_fingerprint": "prep"}
    grouped = {"metadata_access": {"authorization_status": "AUTHORIZED", "source_fingerprint_before_access": "x"}}
    access = {"authorization_status": "CLOSED_AFTER_COMPLETION", "authorization_closed_after_run": True, "source_fingerprint_before_access": "x"}
    assert all(x["status"] == "PASS" for x in validate_handoffs(handoff, step7, config, grouped, access, lock))
    handoff["research_predict_authorized"] = True
    assert any(x["status"] == "FAIL" for x in validate_handoffs(handoff, step7, config, grouped, access, lock))


def test_module_has_no_research_fit_predict_or_model_deserialization_calls():
    source = Path("src/model_interpretation.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    attrs = [node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)]
    assert "fit" not in attrs
    assert "predict" not in attrs
    calls = [node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
    assert "load" not in calls
    assert "joblib" not in source.lower()


def test_default_cli_is_status_only(capsys, monkeypatch):
    from src.model_interpretation import main
    monkeypatch.setattr("sys.argv", ["model_interpretation"])
    assert main() == 0
    assert "no artifact read" in capsys.readouterr().out
