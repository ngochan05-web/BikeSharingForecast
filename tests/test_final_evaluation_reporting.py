from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.final_evaluation_reporting import (
    ReportingError,
    _joined,
    _write_json,
    calendar_coverage,
    recompute_metrics,
    research_success_threshold,
    validate_feature_importance,
    validate_prediction_alignment,
)


@pytest.fixture
def saved_rows():
    predictions = pd.DataFrame(
        {
            "method_id": ["global_mean", "global_mean", "global_mean"],
            "row_identifier": [10, 11, 12],
            "timestamp": ["2012-08-08T00:00", "2012-08-08T01:00", "2012-08-08T03:00"],
            "forecast_origin": ["2012-08-08T00:00", "2012-08-08T00:00", "2012-08-08T00:00"],
            "forecast_hour_index": [0, 1, 3],
            "raw_prediction": [1.0, 2.0, -1.0],
            "clipped_prediction": [1.0, 2.0, 0.0],
        }
    )
    actual = pd.DataFrame(
        {
            "row_identifier": [10, 11, 12],
            "timestamp": ["2012-08-08T00:00", "2012-08-08T01:00", "2012-08-08T03:00"],
            "actual": [1.0, 4.0, 2.0],
        }
    )
    saved_metrics = pd.DataFrame(
        [
            {"method_id": "global_mean", "prediction_type": "raw", "mae": 5 / 3, "rmse": np.sqrt(13 / 3), "r2": -1.7857142857142856},
            {"method_id": "global_mean", "prediction_type": "clipped", "mae": 4 / 3, "rmse": np.sqrt(8 / 3), "r2": -0.7142857142857142},
        ]
    )
    return predictions, actual, saved_metrics


def test_saved_prediction_rows_align_by_identity_and_timestamp(saved_rows):
    pred, actual, _ = saved_rows
    pred_keys, actual_keys = validate_prediction_alignment(pred, actual)
    assert pred_keys == actual_keys
    joined = _joined({"predictions": pred, "actual": actual})
    row = joined[(joined.row_identifier == 12)].iloc[0]
    assert row.residual == 2.0
    assert row.absolute_error == 2.0


def test_row_identity_mismatch_is_rejected(saved_rows):
    pred, actual, _ = saved_rows
    actual.loc[2, "row_identifier"] = 99
    with pytest.raises(ReportingError, match="identities"):
        validate_prediction_alignment(pred, actual)


def test_timestamp_mismatch_is_rejected(saved_rows):
    pred, actual, _ = saved_rows
    actual.loc[1, "timestamp"] = "2012-08-08T02:00"
    with pytest.raises(ReportingError, match="identities"):
        validate_prediction_alignment(pred, actual)


def test_duplicate_prediction_identity_is_rejected(saved_rows):
    pred, actual, _ = saved_rows
    pred.loc[2, ["row_identifier", "timestamp"]] = pred.loc[1, ["row_identifier", "timestamp"]].to_numpy()
    with pytest.raises(ReportingError, match="Duplicate prediction"):
        validate_prediction_alignment(pred, actual)


def test_duplicate_actual_identity_is_rejected(saved_rows):
    pred, actual, _ = saved_rows
    actual.loc[2, ["row_identifier", "timestamp"]] = actual.loc[1, ["row_identifier", "timestamp"]].to_numpy()
    with pytest.raises(ReportingError, match="Duplicate actual"):
        validate_prediction_alignment(pred, actual)


@pytest.mark.parametrize("forbidden", ["actual", "cnt", "casual", "registered"])
def test_prediction_artifact_rejects_target_columns(saved_rows, forbidden):
    pred, actual, _ = saved_rows
    pred[forbidden] = 1
    with pytest.raises(ReportingError, match="target"):
        validate_prediction_alignment(pred, actual)


def test_incorrect_clipping_is_rejected(saved_rows):
    pred, actual, _ = saved_rows
    pred.loc[2, "clipped_prediction"] = -1.0
    with pytest.raises(ReportingError, match="clipping"):
        validate_prediction_alignment(pred, actual)


def test_nonfinite_predictions_are_rejected(saved_rows):
    pred, actual, _ = saved_rows
    pred.loc[0, "raw_prediction"] = np.inf
    with pytest.raises(ReportingError, match="Non-finite"):
        validate_prediction_alignment(pred, actual)


def test_invalid_timestamps_are_rejected(saved_rows):
    pred, actual, _ = saved_rows
    pred.loc[0, "timestamp"] = "not-a-timestamp"
    with pytest.raises((ReportingError, ValueError)):
        validate_prediction_alignment(pred, actual)


def test_metric_recomputation_matches_saved_raw_and_clipped_rows(saved_rows):
    pred, actual, metrics = saved_rows
    rows, max_difference = recompute_metrics(pred, actual, metrics)
    assert len(rows) == 2
    assert max_difference < 1e-10
    assert next(r for r in rows if r["prediction_type"] == "raw")["r2"] < 0


def test_saved_metric_mismatch_is_rejected(saved_rows):
    pred, actual, metrics = saved_rows
    metrics.loc[0, "mae"] += 0.5
    with pytest.raises(ReportingError, match="Metric mismatch"):
        recompute_metrics(pred, actual, metrics)


def test_missing_metric_variant_is_rejected(saved_rows):
    pred, actual, metrics = saved_rows
    metrics = metrics.iloc[:1]
    with pytest.raises(ReportingError, match="Missing or duplicate"):
        recompute_metrics(pred, actual, metrics)


def test_success_threshold_uses_evaluation_baseline_value():
    result = research_success_threshold(100.0, 78.0)
    assert result["target_mae"] == 80.0
    assert result["improvement_pct"] == 22.0
    assert result["criterion_met"] is True


def test_success_threshold_does_not_pass_when_candidate_exceeds_threshold():
    result = research_success_threshold(100.0, 82.0)
    assert result["criterion_met"] is False


def test_calendar_coverage_counts_missing_hours_without_filling():
    actual = pd.DataFrame({"timestamp": ["2012-08-08T00:00", "2012-08-08T01:00", "2012-08-08T03:00"]})
    result = calendar_coverage(actual, start="2012-08-08 00:00", end="2012-08-08 03:00")
    assert result["expected_hours"] == 4
    assert result["observed_hours"] == 3
    assert result["missing_hours"] == 1


def test_calendar_coverage_rejects_duplicate_or_out_of_range_timestamps():
    duplicate = pd.DataFrame({"timestamp": ["2012-08-08T00:00", "2012-08-08T00:00"]})
    with pytest.raises(ReportingError, match="unique"):
        calendar_coverage(duplicate, start="2012-08-08", end="2012-08-08T01:00")
    outside = pd.DataFrame({"timestamp": ["2012-08-08T02:00"]})
    with pytest.raises(ReportingError, match="outside"):
        calendar_coverage(outside, start="2012-08-08", end="2012-08-08T01:00")


def test_feature_importance_requires_aligned_unique_finite_values():
    transformed = pd.DataFrame(
        {"transformed_feature_name": [f"f{i}" for i in range(3)], "source_feature": ["a", "a", "b"], "importance": [0.5, 0.3, 0.2]}
    )
    grouped = pd.DataFrame({"source_feature_group": ["a", "b"], "importance_sum": [0.8, 0.2]})
    top = validate_feature_importance(transformed, grouped, expected_transformed=3, expected_groups=2)
    assert list(top.transformed_feature_name) == ["f0", "f1", "f2"]
    transformed.loc[1, "transformed_feature_name"] = "f0"
    with pytest.raises(ReportingError, match="incomplete/non-unique"):
        validate_feature_importance(transformed, grouped, expected_transformed=3, expected_groups=2)


def test_strict_json_rejects_nan(tmp_path: Path):
    with pytest.raises(ValueError):
        _write_json(tmp_path / "bad.json", {"value": float("nan")})


def test_reporting_module_has_no_model_fit_or_predict_path():
    source = Path("src/final_evaluation_reporting.py").read_text(encoding="utf-8")
    assert ".fit(" not in source
    assert ".predict(" not in source
    assert "joblib.load" not in source


def test_import_does_not_create_reporting_outputs():
    from src import final_evaluation_reporting as module

    assert callable(module.preflight)
    assert callable(module.build_report)

