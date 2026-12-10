"""Synthetic tests for artifact-only model comparison helpers."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import model_comparison as comparison


def test_alignment_accepts_equal_timestamp_and_actual_sequences() -> None:
    times = pd.date_range("2012-03-16", periods=3478, freq="h")
    frames = {
        "baseline": pd.DataFrame({"timestamp": times, "actual_cnt": np.arange(len(times))}),
        "model": pd.DataFrame({"timestamp": times, "actual": np.arange(len(times))}),
    }
    result = comparison._validate_alignment(frames)
    assert len(result) == 3478
    assert list(result.columns) == ["timestamp", "actual"]


def test_alignment_rejects_timestamp_mismatch() -> None:
    times = pd.date_range("2012-03-16", periods=3478, freq="h")
    other = times.copy()
    other_values = other.to_numpy(copy=True)
    other_values[-1] += np.timedelta64(1, "h")
    frames = {
        "baseline": pd.DataFrame({"timestamp": times, "actual_cnt": np.arange(len(times))}),
        "model": pd.DataFrame({"timestamp": other_values, "actual": np.arange(len(times))}),
    }
    with pytest.raises(ValueError, match="Timestamp"):
        comparison._validate_alignment(frames)


def test_alignment_rejects_actual_mismatch() -> None:
    times = pd.date_range("2012-03-16", periods=3478, freq="h")
    frames = {
        "baseline": pd.DataFrame({"timestamp": times, "actual_cnt": np.arange(len(times))}),
        "model": pd.DataFrame({"timestamp": times, "actual": np.arange(len(times)) + 1}),
    }
    with pytest.raises(ValueError, match="Actual"):
        comparison._validate_alignment(frames)


def test_metric_recomputation_uses_unrounded_synthetic_values() -> None:
    actual = pd.Series([2.0, 4.0, 8.0])
    predicted = pd.Series([2.25, 3.5, 8.125])
    result = comparison._metrics_from_prediction(actual, predicted)
    expected_mae = np.mean(np.abs(actual.to_numpy() - predicted.to_numpy()))
    expected_rmse = np.sqrt(np.mean((actual.to_numpy() - predicted.to_numpy()) ** 2))
    assert result["mae"] == pytest.approx(expected_mae)
    assert result["rmse"] == pytest.approx(expected_rmse)


def test_ranking_uses_separate_metrics_and_name_for_exact_ties() -> None:
    metrics = pd.DataFrame([
        {"method": "Zulu", "mae": 1.0, "rmse": 3.0, "r2": .7},
        {"method": "Alpha", "mae": 1.0, "rmse": 2.0, "r2": .8},
        {"method": "Other", "mae": 2.0, "rmse": 1.0, "r2": .6},
    ])
    result = comparison.rank_validation_metrics(metrics)
    assert result.method.tolist() == ["Alpha", "Zulu", "Other"]
    assert result.initial_validation_rank.tolist() == [1, 2, 3]
    assert result.loc[result.method == "Alpha", "mae_rank"].item() == 1
    assert result.loc[result.method == "Other", "rmse_rank"].item() == 1


def test_success_criterion_uses_hourly_baseline_and_fixed_target() -> None:
    result = comparison.compute_success_criterion("Synthetic", 100.0, 79.0)
    assert result["target_validation_mae"] == pytest.approx(80)
    assert result["actual_improvement_pct"] == pytest.approx(21)
    assert result["improvement_margin_percentage_points"] == pytest.approx(1)
    assert result["target_met"] is True


def test_success_criterion_preserves_negative_improvement() -> None:
    result = comparison.compute_success_criterion("Synthetic", 100.0, 110.0)
    assert result["actual_improvement_pct"] == pytest.approx(-10)
    assert result["target_met"] is False


def test_generalization_gap_and_zero_denominator_are_descriptive() -> None:
    result = comparison.compute_generalization_row(
        "Synthetic", {"mae": 0, "rmse": 1, "r2": .9}, {"mae": 2, "rmse": 3, "r2": .5}
    )
    assert result["mae_gap"] == pytest.approx(2)
    assert result["rmse_gap"] == pytest.approx(2)
    assert result["r2_gap"] == pytest.approx(.4)
    assert result["validation_train_mae_ratio"] is None
    assert "not a standalone overfitting test" in result["interpretation"]


def test_grouped_importance_aligns_by_feature_name_not_row_order() -> None:
    names = [f"feature_{i}" for i in range(20)]
    importance = np.full(20, 1 / 20)
    rf = pd.DataFrame({"engineered_feature_name": names, "total_importance": importance})
    gb = pd.DataFrame({"candidate_feature": names[::-1], "importance": importance[::-1]})
    result = comparison.validate_grouped_importances(rf, gb)
    assert len(result) == 20
    assert set(result.feature_name) == set(names)
    assert result.random_forest_importance.sum() == pytest.approx(1)
    assert result.gradient_boosting_importance.sum() == pytest.approx(1)


def test_grouped_importance_rejects_missing_feature() -> None:
    names = [f"feature_{i}" for i in range(20)]
    rf = pd.DataFrame({"engineered_feature_name": names, "total_importance": np.full(20, .05)})
    gb = pd.DataFrame({"candidate_feature": names[:-1] + ["other"], "importance": np.full(20, .05)})
    with pytest.raises(ValueError, match="mappings"):
        comparison.validate_grouped_importances(rf, gb)


def test_student_observation_and_status_are_preserved() -> None:
    current = pd.DataFrame({"observation_id": ["A", "B"], "evidence": ["new", "new"], "student_observation": ["", ""], "student_review_status": ["PENDING", "PENDING"]})
    previous = pd.DataFrame({"observation_id": ["A"], "student_observation": ["group text"], "student_review_status": ["IN_REVIEW"]})
    merged = comparison.merge_student_observations(current, previous)
    assert merged.loc[0, "student_observation"] == "group text"
    assert merged.loc[0, "student_review_status"] == "IN_REVIEW"
    assert merged.loc[1, "student_review_status"] == "PENDING"


def test_module_does_not_import_or_call_model_training_or_prediction() -> None:
    tree = ast.parse(Path(comparison.__file__).read_text(encoding="utf-8"))
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert not any(name and any(part in name for part in ("linear_regression_model", "random_forest_model", "gradient_boosting_model")) for name in imported)
    calls = [node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
    assert "fit" not in calls
    assert "predict" not in calls


def test_missing_artifact_is_reported(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="không tồn tại"):
        comparison._read_csv(tmp_path / "absent.csv")



def test_observation_register_has_required_topics_and_pending_student_fields() -> None:
    methods = ["Global Mean", "Hourly Mean", "Hour ? Workingday Mean", "Linear Regression", "Random Forest", "Gradient Boosting"]
    metrics = pd.DataFrame([
        {"method": method, "split": split, "mae": float(i + 1), "rmse": float(i + 2), "r2": .5}
        for i, method in enumerate(methods) for split in ("train", "validation")
    ])
    improvement = pd.DataFrame([
        {"model": model, "baseline": baseline, "split": "validation", "improvement_pct": 1.0}
        for model in ("Linear Regression", "Random Forest", "Gradient Boosting")
        for baseline in methods[:3]
    ])
    target = pd.DataFrame([{"model": model, "actual_improvement_pct": 1.0, "target_met": False} for model in methods[3:]])
    generalization = pd.DataFrame([{"method": method, "mae_gap": 1.0} for method in methods[3:]])
    clipping = pd.DataFrame([{"model": model, "split": split, "negative_prediction_count": 0, "negative_prediction_pct": 0.0} for model in methods[3:] for split in ("train", "validation")])
    grouped = pd.DataFrame({"feature_name": [f"feature_{i}" for i in range(20)], "random_forest_importance": np.full(20, .05), "gradient_boosting_importance": np.full(20, .05)})
    observations = comparison._make_observations(metrics, improvement, target, generalization, clipping, grouped, pd.DataFrame())
    assert len(observations) == 15
    assert observations.topic.tolist() == [
        "Global Mean baseline", "Hourly Mean baseline", "Hour x Workingday baseline",
        "Linear Regression versus baselines", "Random Forest versus baselines",
        "Gradient Boosting versus baselines", "Validation ranking", "RMSE and R-squared",
        "20% MAE target", "Train-validation gap", "Recorded runtime",
        "Actual versus predicted", "Validation time series", "Raw versus clipped predictions",
        "Feature importance limits",
    ]
    assert observations.student_observation.eq("").all()
    assert observations.student_review_status.eq("PENDING").all()
