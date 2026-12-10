"""Regression tests for Linear Regression reporting using small synthetic data."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.linear_regression_reporting import (
    FIGURE_NAMES,
    OBSERVATION_SCHEMA,
    _merge_student_observations,
    _observation_rows,
    _first_week_aligned_series,
    create_figures,
    validate_training_artifacts,
)


def _artifacts() -> tuple[pd.DataFrame, ...]:
    actual = np.array([10.0, 20.0, 30.0])
    raw = np.array([-2.0, 19.0, 34.0])
    clipped = np.maximum(raw, 0.0)
    metrics = pd.DataFrame([
        {"split": "train", "prediction_type": kind, "n_samples": 4, **_metric([1, 2, 3, 4], [1, 2, 3, 4] if kind == "clipped" else [1, 2, 3, 4])}
        for kind in ("raw", "clipped")
    ] + [
        {"split": "validation", "prediction_type": "raw", "n_samples": 3, **_metric(actual, raw)},
        {"split": "validation", "prediction_type": "clipped", "n_samples": 3, **_metric(actual, clipped)},
    ])
    predictions = pd.DataFrame({
        "timestamp": pd.date_range("2012-03-16", periods=3, freq="h"),
        "actual_cnt": actual,
        "raw_prediction": raw,
        "clipped_prediction": clipped,
        "residual": actual - clipped,
        "absolute_error": np.abs(actual - clipped),
        "squared_error": (actual - clipped) ** 2,
    })
    diagnostics = pd.DataFrame([
        {"split": "train", "n_samples": 4, "negative_prediction_count": 1,
         "negative_prediction_pct": 25.0, "raw_prediction_min": -1.0,
         "raw_prediction_max": 4.0, "raw_prediction_mean": 2.0,
         "clipped_prediction_min": 0.0, "clipped_prediction_max": 4.0,
         "clipped_prediction_mean": 2.5, "changed_prediction_count": 1},
        {"split": "validation", "n_samples": 3, "negative_prediction_count": 1,
         "negative_prediction_pct": 100.0 / 3.0, "raw_prediction_min": -2.0,
         "raw_prediction_max": 34.0, "raw_prediction_mean": 17.0,
         "clipped_prediction_min": 0.0, "clipped_prediction_max": 34.0,
         "clipped_prediction_mean": 53.0 / 3.0, "changed_prediction_count": 1},
    ])
    baseline_metrics = pd.DataFrame({"split": ["train", "validation"]})
    baseline_predictions = pd.DataFrame({
        "timestamp": predictions["timestamp"],
        "actual_cnt": actual,
        "global_mean_prediction": [1.0, 2.0, 3.0],
        "hourly_mean_prediction": [2.0, 3.0, 4.0],
        "hour_workingday_prediction": [3.0, 4.0, 5.0],
    })
    comparison = pd.DataFrame([
        {"split": "validation", "prediction_type": "clipped", "baseline_name": name,
         "baseline_mae": mae, "improvement_pct": 0.0}
        for name, mae in (("global_mean", 20.0), ("hourly_mean", 15.0), ("hour_workingday_mean", 14.0))
    ])
    coefficients = pd.DataFrame({
        "feature_name": [f"feature_{i}" for i in range(5)],
        "coefficient": [-2.0, -1.0, 0.0, 1.0, 2.0],
        "absolute_coefficient": [2.0, 1.0, 0.0, 1.0, 2.0],
        "sign": ["negative", "negative", "zero", "positive", "positive"],
        "rank": [1, 2, 3, 2, 1],
    })
    return metrics, predictions, diagnostics, baseline_metrics, baseline_predictions, comparison, coefficients


def _metric(actual: np.ndarray | list[float], predicted: np.ndarray | list[float]) -> dict[str, float]:
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    error = actual_values - predicted_values
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    r2 = float(1.0 - np.sum(error**2) / np.sum((actual_values - actual_values.mean()) ** 2))
    return {"mae": mae, "rmse": rmse, "r2": r2}


def test_validate_artifacts_recalculates_metrics_and_checks_alignment() -> None:
    metrics, predictions, diagnostics, base_metrics, base_predictions, *_ = _artifacts()
    result = validate_training_artifacts(
        metrics, predictions, diagnostics, base_metrics, base_predictions,
        expected_train_rows=4,
        expected_validation_rows=3,
    )
    assert result["metrics_rows"] == 4
    assert result["validation_prediction_rows"] == 3
    assert result["timestamp_and_actual_match_baseline"] is True
    assert result["validation_metrics_recalculated"]["clipped"]["mae"] == pytest.approx(5.0)


def test_validate_artifacts_rejects_incorrect_residual_or_misaligned_baseline() -> None:
    metrics, predictions, diagnostics, base_metrics, base_predictions, *_ = _artifacts()
    broken = predictions.copy()
    broken.loc[0, "residual"] += 1
    with pytest.raises(ValueError, match="Residual"):
        validate_training_artifacts(metrics, broken, diagnostics, base_metrics, base_predictions, expected_train_rows=4, expected_validation_rows=3)
    with pytest.raises(ValueError, match="Timestamp"):
        validate_training_artifacts(metrics, predictions, diagnostics, base_metrics, base_predictions.iloc[::-1], expected_train_rows=4, expected_validation_rows=3)


def test_observations_have_12_prompts_and_preserve_student_text(tmp_path) -> None:
    metrics, predictions, diagnostics, _, _, comparison, coefficients = _artifacts()
    observations = _observation_rows(metrics, comparison, predictions, diagnostics, coefficients)
    assert len(observations) == 12
    assert tuple(observations.columns) == OBSERVATION_SCHEMA
    path = tmp_path / "observations.csv"
    observations.loc[0, "student_observation"] = "Nhận định nhóm"
    observations.loc[0, "student_review_status"] = "student_reviewed_pending_approval"
    observations.to_csv(path, index=False)
    merged = _merge_student_observations(_observation_rows(metrics, comparison, predictions, diagnostics, coefficients), path)
    assert merged.loc[0, "student_observation"] == "Nhận định nhóm"
    assert merged.loc[0, "student_review_status"] == "student_reviewed_pending_approval"


def test_create_figures_writes_six_valid_pngs(tmp_path) -> None:
    metrics, predictions, diagnostics, _, baseline_predictions, comparison, coefficients = _artifacts()
    paths = create_figures(metrics, comparison, predictions, baseline_predictions, diagnostics, coefficients, tmp_path)
    assert [p.name for p in paths] == list(FIGURE_NAMES)
    for path in paths:
        assert path.is_file() and path.stat().st_size > 0
        with path.open("rb") as stream:
            assert stream.read(8) == b"\x89PNG\r\n\x1a\n"


def test_generated_report_and_coefficients_are_strict_and_aligned() -> None:
    from src.linear_regression_reporting import COEFFICIENTS_PATH, REPORT_PATH

    assert COEFFICIENTS_PATH.is_file()
    assert REPORT_PATH.is_file()
    report = json.loads(
        REPORT_PATH.read_text(encoding="utf-8"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
    )
    coefficients = pd.read_csv(COEFFICIENTS_PATH)
    assert len(coefficients) == report["model"]["coefficient_count"] == 116
    assert coefficients["feature_name"].is_unique
    assert np.isfinite(coefficients["coefficient"]).all()
    assert report["data_scope"]["test_evaluated"] is False
    assert report["academic_acceptance"] is False


def test_first_week_series_keeps_missing_hours_as_gaps() -> None:
    metrics, predictions, diagnostics, _, baseline_predictions, *_ = _artifacts()
    # Three observed hours are deliberately nonconsecutive in this unit fixture.
    predictions = predictions.copy()
    baseline_predictions = baseline_predictions.copy()
    predictions.loc[1, "timestamp"] += pd.Timedelta(hours=2)
    predictions.loc[2, "timestamp"] += pd.Timedelta(hours=4)
    baseline_predictions["timestamp"] = predictions["timestamp"]

    aligned = _first_week_aligned_series(predictions, baseline_predictions)

    assert len(aligned) == 168
    assert aligned["actual_cnt"].notna().sum() == 3
    assert aligned["actual_cnt"].isna().sum() == 165
    assert aligned["clipped_prediction"].isna().sum() == 165
    assert aligned["hourly_mean_prediction"].isna().sum() == 165

