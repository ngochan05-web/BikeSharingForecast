"""Synthetic-only tests for Gradient Boosting reporting helpers."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingRegressor

from src import gradient_boosting_model
from src.gradient_boosting_reporting import (
    _json_safe,
    _require_no_test_metrics,
    build_baseline_comparison,
    build_generalization_diagnostics,
    build_model_comparison,
    build_validation_prediction_table,
    build_gradient_boosting_tree_statistics,
    build_staged_metric_table,
    _merge_gradient_boosting_observations,
)


def test_gradient_boosting_tree_statistics_describe_each_stage() -> None:
    X = np.arange(24, dtype=float).reshape(12, 2)
    y = pd.Series(np.linspace(2.0, 9.0, len(X)))
    estimator = GradientBoostingRegressor(n_estimators=4, max_depth=2, random_state=42).fit(X, y)
    result = build_gradient_boosting_tree_statistics(estimator)
    assert len(result) == 4
    assert result.stage.tolist() == [1, 2, 3, 4]
    assert (result.max_depth <= 2).all()
    assert (result.node_count >= result.leaf_count).all()


def test_staged_metrics_are_descriptive_and_final_stage_matches_estimator() -> None:
    X = np.arange(30, dtype=float).reshape(15, 2)
    y_train = pd.Series(np.linspace(1.0, 10.0, len(X)), index=range(100, 115))
    estimator = GradientBoostingRegressor(n_estimators=3, max_depth=1, random_state=42).fit(X, y_train)
    X_validation = X[:6].copy()
    y_validation = pd.Series(np.linspace(2.0, 7.0, 6), index=range(200, 206))
    result = build_staged_metric_table(estimator, X, y_train, X_validation, y_validation)
    assert len(result) == 6
    assert set(result.split) == {"train", "validation"}
    final = result.query("split == 'validation'").iloc[-1]
    raw = estimator.predict(X_validation)
    clipped = np.maximum(0.0, raw)
    expected_mae = np.mean(np.abs(y_validation.to_numpy() - clipped))
    assert final.stage == 3
    assert final.clipped_mae == pytest.approx(expected_mae)
    assert not result.stage.isna().any()


def test_staged_metrics_reject_nonfinite_predictions() -> None:
    class BadEstimator:
        def staged_predict(self, matrix):
            yield np.full(matrix.shape[0], np.inf)

    with pytest.raises(ValueError, match="Invalid staged prediction"):
        build_staged_metric_table(
            BadEstimator(), np.ones((2, 1)), pd.Series([1.0, 2.0]),
            np.ones((1, 1)), pd.Series([1.0]),
        )


def test_observation_regeneration_preserves_student_fields(tmp_path) -> None:
    path = tmp_path / "observations.csv"
    pd.DataFrame([{
        "observation_id": "gb01",
        "student_observation": "group-authored note",
        "student_review_status": "reviewed_by_group",
    }]).to_csv(path, index=False)
    generated = pd.DataFrame([{
        "observation_id": "gb01", "topic": "new evidence", "evidence": "updated",
        "source_artifact": "metrics.csv", "split": "validation", "guiding_question": "Why?",
        "interpretation_caution": "Descriptive only.", "student_observation": "",
        "student_review_status": "pending_student_review",
    }])
    result = _merge_gradient_boosting_observations(generated, path)
    assert result.loc[0, "student_observation"] == "group-authored note"
    assert result.loc[0, "student_review_status"] == "reviewed_by_group"
    assert result.loc[0, "evidence"] == "updated"


def _candidate_metrics() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"split": split, "prediction_type": kind, "n_samples": 4,
             "mae": mae, "rmse": rmse, "r2": r2, "r2_status": "defined"}
            for split, mae, rmse, r2 in (
                ("train", 2.0, 2.5, 0.8),
                ("validation", 4.0, 5.0, 0.5),
            )
            for kind in ("raw", "clipped")
        ]
    )


def _reference_metrics(label: str, multiplier: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"split": split, "prediction_type": "clipped", "baseline_name": label,
             "mae": mae * multiplier, "rmse": rmse * multiplier, "r2": r2}
            for split, mae, rmse, r2 in (
                ("train", 3.0, 4.0, 0.7),
                ("validation", 5.0, 6.0, 0.4),
            )
        ]
    )


def test_baseline_comparison_calculates_all_splits_and_improvement() -> None:
    baselines = pd.concat(
        [
            _reference_metrics("global_mean", 1.0),
            _reference_metrics("hourly_mean", 2.0),
            _reference_metrics("hour_workingday_mean", 3.0),
        ],
        ignore_index=True,
    )
    actual = build_baseline_comparison(baselines, _candidate_metrics())

    assert len(actual) == 6
    hourly_validation = actual.loc[
        (actual["split"] == "validation")
        & (actual["reference_baseline"] == "Hourly Mean")
    ].iloc[0]
    assert hourly_validation["candidate_mae"] == 4.0
    assert hourly_validation["reference_mae"] == 10.0
    assert hourly_validation["mae_difference_candidate_minus_reference"] == -6.0
    assert hourly_validation["improvement_pct"] == pytest.approx(60.0)


def test_model_comparison_uses_candidate_minus_reference_sign() -> None:
    linear = _candidate_metrics().assign(mae=lambda f: f.mae + 1, rmse=lambda f: f.rmse + 1)
    forest = _candidate_metrics().assign(mae=lambda f: f.mae + 2, rmse=lambda f: f.rmse + 2)
    result = build_model_comparison(linear, forest, _candidate_metrics())

    assert len(result) == 4
    validation_lr = result.loc[
        (result["split"] == "validation")
        & (result["reference_model"] == "Linear Regression")
    ].iloc[0]
    assert validation_lr["mae_difference_candidate_minus_reference"] == -1
    assert validation_lr["mae_improvement_pct"] == pytest.approx(20.0)


def test_model_comparison_rejects_test_metric() -> None:
    linear = pd.concat(
        [_candidate_metrics(), pd.DataFrame([{"split": "test", "prediction_type": "clipped"}])],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="test"):
        build_model_comparison(linear, _candidate_metrics(), _candidate_metrics())


def test_validation_table_joins_by_timestamp_and_calculates_errors() -> None:
    times = pd.date_range("2012-03-16", periods=4, freq="h")
    validation = pd.DataFrame({"timestamp": times, "cnt": [10, 20, 30, 40]})
    # Sources are deliberately reversed; joins must align by timestamp, not row order.
    order = [3, 2, 1, 0]
    baseline = pd.DataFrame(
        {"timestamp": times[order], "actual_cnt": np.array([10, 20, 30, 40])[order],
         "global_mean_prediction": 1.0, "hourly_mean_prediction": 2.0,
         "hour_workingday_prediction": 3.0}
    )
    lr = pd.DataFrame(
        {"timestamp": times[order], "actual": np.array([10, 20, 30, 40])[order],
         "clipped_prediction": 4.0}
    )
    rf = lr.rename(columns={"clipped_prediction": "clipped_prediction"}).copy()
    raw = pd.Series([-2.0, 18.25, 35.0, 42.0], index=validation.index)
    clipped = raw.clip(lower=0.0)
    predictions = {"raw_prediction": raw, "clipped_prediction": clipped}

    result = build_validation_prediction_table(validation, predictions, baseline, lr, rf)

    assert result["timestamp"].tolist() == list(times)
    assert result["actual"].tolist() == [10, 20, 30, 40]
    assert result["residual"].tolist() == [10.0, 1.75, -5.0, -2.0]
    assert result["absolute_error"].tolist() == [10.0, 1.75, 5.0, 2.0]
    assert result["squared_error"].tolist() == [100.0, 3.0625, 25.0, 4.0]
    assert result.loc[1, "raw_prediction"] == 18.25


def test_validation_table_rejects_actual_mismatch() -> None:
    times = pd.date_range("2012-03-16", periods=2, freq="h")
    validation = pd.DataFrame({"timestamp": times, "cnt": [10, 20]})
    baseline = pd.DataFrame(
        {"timestamp": times, "actual_cnt": [10, 99], "global_mean_prediction": [0, 0],
         "hourly_mean_prediction": [0, 0], "hour_workingday_prediction": [0, 0]}
    )
    other = pd.DataFrame({"timestamp": times, "actual": [10, 20], "clipped_prediction": [0, 0]})
    candidate = {"raw_prediction": pd.Series([0, 0]), "clipped_prediction": pd.Series([0, 0])}
    with pytest.raises(ValueError, match="Actual"):
        build_validation_prediction_table(validation, candidate, baseline, other, other)


def test_validation_table_rejects_candidate_prediction_index_mismatch() -> None:
    times = pd.date_range("2012-03-16", periods=2, freq="h")
    validation = pd.DataFrame({"timestamp": times, "cnt": [10, 20]})
    baseline = pd.DataFrame(
        {"timestamp": times, "actual_cnt": [10, 20], "global_mean_prediction": [0, 0],
         "hourly_mean_prediction": [0, 0], "hour_workingday_prediction": [0, 0]}
    )
    other = pd.DataFrame({"timestamp": times, "actual": [10, 20], "clipped_prediction": [0, 0]})
    candidate = {
        "raw_prediction": pd.Series([0, 0], index=[1, 0]),
        "clipped_prediction": pd.Series([0, 0], index=[1, 0]),
    }
    with pytest.raises(ValueError, match="index validation"):
        build_validation_prediction_table(validation, candidate, baseline, other, other)


def test_validation_table_rejects_nonfinite_candidate_prediction() -> None:
    times = pd.date_range("2012-03-16", periods=2, freq="h")
    validation = pd.DataFrame({"timestamp": times, "cnt": [10, 20]})
    baseline = pd.DataFrame(
        {"timestamp": times, "actual_cnt": [10, 20], "global_mean_prediction": [0, 0],
         "hourly_mean_prediction": [0, 0], "hour_workingday_prediction": [0, 0]}
    )
    other = pd.DataFrame({"timestamp": times, "actual": [10, 20], "clipped_prediction": [0, 0]})
    candidate = {
        "raw_prediction": pd.Series([0, np.inf]),
        "clipped_prediction": pd.Series([0, np.inf]),
    }
    with pytest.raises(ValueError, match="NaN hoặc Infinity"):
        build_validation_prediction_table(validation, candidate, baseline, other, other)


def test_generalization_diagnostics_are_descriptive_and_exact() -> None:
    candidate = _candidate_metrics()
    refs = {"Linear Regression": _candidate_metrics().assign(mae=lambda f: f.mae + 1)}
    result = build_generalization_diagnostics(candidate, refs)
    gb = result.loc[result["model_name"] == "Gradient Boosting"].iloc[0]

    assert gb["mae_gap_validation_minus_train"] == 2.0
    assert gb["validation_train_mae_ratio"] == 2.0
    assert gb["rmse_gap_validation_minus_train"] == 2.5
    assert gb["r2_gap_train_minus_validation"] == pytest.approx(0.3)


def test_generalization_diagnostics_handles_zero_train_mae() -> None:
    metrics = _candidate_metrics()
    metrics.loc[(metrics.split == "train") & (metrics.prediction_type == "clipped"), "mae"] = 0.0
    result = build_generalization_diagnostics(metrics, {})
    assert pd.isna(result.loc[0, "validation_train_mae_ratio"])


def test_json_safe_converts_nonfinite_numbers_to_null() -> None:
    safe = _json_safe({"values": np.array([1.5, np.inf]), "missing": pd.NA})
    serialized = json.dumps(safe, allow_nan=False)
    assert json.loads(serialized) == {"values": [1.5, None], "missing": None}


def test_test_metric_guard_rejects_test_rows() -> None:
    with pytest.raises(ValueError, match="test"):
        _require_no_test_metrics(pd.DataFrame({"split": ["train", "test"]}), "fixture")


def test_default_entrypoint_does_not_run_experiment(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_if_called() -> None:
        raise AssertionError("research runner must require the explicit flag")

    pipeline = SimpleNamespace(
        named_steps={"regressor": SimpleNamespace(get_params=lambda **_: {"n_estimators": 100})}
    )
    monkeypatch.setattr(gradient_boosting_model, "build_gradient_boosting_pipeline", lambda: pipeline)
    monkeypatch.setattr("src.gradient_boosting_reporting.run_gradient_boosting_experiment", fail_if_called)
    gradient_boosting_model.main([])
