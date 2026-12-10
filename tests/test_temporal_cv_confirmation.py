"""Synthetic contract checks for the Step 7A.1 handoff validator."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import pandas as pd

from src.temporal_cv_confirmation import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    DERIVED_FEATURES,
    EXCLUDED_FEATURES,
    NUMERICAL_FEATURES,
    RAW_FEATURES,
    _write_json,
    baseline_cv_readiness,
    model_cv_readiness,
    validate_fingerprint_consistency,
    validate_feature_schema,
    validate_fold_membership_counts,
    validate_gap_policy,
    validate_metric_policy,
)


def _schema() -> dict:
    return {
        "features": RAW_FEATURES + DERIVED_FEATURES,
        "raw_input_features": RAW_FEATURES.copy(),
        "derived_features": DERIVED_FEATURES.copy(),
        "categorical_features": CATEGORICAL_FEATURES.copy(),
        "binary_features": BINARY_FEATURES.copy(),
        "numerical_features": NUMERICAL_FEATURES.copy(),
        "excluded_features": EXCLUDED_FEATURES.copy(),
    }


def _metric_policy() -> dict:
    return {
        "primary": "MAE",
        "secondary": ["RMSE", "R2"],
        "tuning_primary_aggregation": "unweighted_mean_fold_mae",
        "standard_deviation": "population",
        "standard_deviation_ddof": 0,
        "pooled_oof_mae": "additional_summary",
        "clipping": "max(0, raw_prediction)",
        "round_before_metrics": False,
        "random_state": 42,
    }


def test_confirmed_18_feature_schema_is_valid():
    assert validate_feature_schema(_schema()) == []


@pytest.mark.parametrize("forbidden", ["cnt", "casual", "registered", "timestamp", "instant"])
def test_schema_rejects_target_or_metadata_columns(forbidden):
    schema = _schema()
    schema["features"].append(forbidden)
    assert validate_feature_schema(schema)


def test_schema_rejects_duplicates_and_inconsistent_feature_groups():
    schema = _schema()
    schema["derived_features"].append("hour_sin")
    assert validate_feature_schema(schema)


def test_gap_zero_requires_explicit_rationale():
    assert validate_gap_policy(0, "completed labels available at origin") == []
    assert validate_gap_policy(0, "")


@pytest.mark.parametrize("gap", [-1, 24, True, 0.0])
def test_gap_rejects_unconfirmed_or_invalid_values(gap):
    assert validate_gap_policy(gap, "rationale")


def test_metric_contract_captures_requested_aggregation_and_rounding():
    assert validate_metric_policy(_metric_policy()) == []
    policy = _metric_policy()
    policy["standard_deviation_ddof"] = 1
    assert validate_metric_policy(policy)


def test_readiness_keeps_baseline_and_operational_model_cv_scopes_separate():
    assert baseline_cv_readiness([], test_isolated=True)
    assert not baseline_cv_readiness(["fold metadata mismatch"], test_isolated=True)
    assert not baseline_cv_readiness([], test_isolated=False)
    assert not model_cv_readiness(forecast_origin_schedule=None, weather_source_verified=False)
    assert model_cv_readiness(forecast_origin_schedule="daily", weather_source_verified=True)


def test_fingerprint_mismatch_is_rejected():
    with pytest.raises(ValueError, match="fingerprint"):
        validate_fingerprint_consistency("abc", ["def", "def"])


def test_fold_metadata_row_count_mismatch_is_rejected():
    summary = pd.DataFrame([{"fold_id": "fold_1", "train_rows": 1, "validation_rows": 1}])
    membership = pd.DataFrame([
        {"fold_id": "fold_1", "row_identifier": 1, "timestamp": "2011-01-01 00:00:00", "split_role": "train"},
        {"fold_id": "fold_1", "row_identifier": 2, "timestamp": "2011-01-01 01:00:00", "split_role": "validation"},
    ])
    validate_fold_membership_counts(summary, membership)
    summary.loc[0, "validation_rows"] = 2
    with pytest.raises(ValueError, match="row count"):
        validate_fold_membership_counts(summary, membership)


def test_module_does_not_import_or_call_model_fit_predict():
    module_path = Path(__file__).parents[1] / "src" / "temporal_cv_confirmation.py"
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    assert not any(name.startswith(("sklearn", "src.linear_regression", "src.random_forest", "src.gradient_boosting")) for name in imported)
    calls = {node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
    assert "fit" not in calls
    assert "predict" not in calls


def test_json_writer_uses_strict_json(tmp_path):
    path = tmp_path / "strict.json"
    _write_json(path, {"ok": True, "r2": None})
    assert json.loads(path.read_text(encoding="utf-8")) == {"ok": True, "r2": None}
    with pytest.raises(ValueError):
        _write_json(path, {"bad": float("nan")})
