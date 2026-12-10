"""Synthetic tests for baseline-only temporal CV orchestration."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.baseline_cv import (
    _aggregate_metrics,
    _fallback_diagnostics,
    _improvement_table,
    _make_profiles,
    _observations,
    _prediction_sources,
    _reference_targets,
    evaluate_baseline_fold,
    main,
)
from src.metrics import calculate_regression_metrics


@pytest.fixture
def fold_data():
    train_idx = pd.date_range("2011-01-01", periods=4, freq="h")
    valid_idx = pd.date_range("2011-01-05", periods=4, freq="h")
    X_train = pd.DataFrame({"hr": [1, 1, 2, 2], "workingday": [0, 0, 1, 1]}, index=train_idx)
    y_train = pd.Series([10.0, 30.0, 20.0, 40.0], index=train_idx, name="cnt")
    X_valid = pd.DataFrame({"hr": [1, 3, 2, 3], "workingday": [0, 1, 0, 1]}, index=valid_idx)
    y_valid = pd.Series([12.0, 35.0, 24.0, 31.0], index=valid_idx, name="cnt")
    metadata = {
        "train_start": train_idx[0], "train_end": train_idx[-1],
        "validation_start": valid_idx[0], "validation_end": valid_idx[-1],
    }
    return X_train, y_train, X_valid, y_valid, metadata


def test_fold_fits_each_baseline_and_aligns_observed_oof_rows(fold_data):
    X_train, y_train, X_valid, y_valid, metadata = fold_data
    result = evaluate_baseline_fold("fold_1", X_train, y_train, X_valid, y_valid, metadata)
    assert set(result["estimators"]) == {"global_mean", "hourly_mean", "hour_workingday_mean"}
    assert len(result["metric_rows"]) == 3
    assert all(len(frame) == 4 for frame in result["oof_frames"])
    assert all(frame.timestamp.equals(pd.Series(X_valid.index)) for frame in result["oof_frames"])


def test_global_mean_uses_fold_train_only(fold_data):
    X_train, y_train, X_valid, y_valid, metadata = fold_data
    result = evaluate_baseline_fold("fold_1", X_train, y_train, X_valid, y_valid, metadata)
    pred = result["oof_frames"][0].prediction
    assert np.allclose(pred, y_train.mean())
    assert y_valid.mean() != y_train.mean()


def test_hourly_and_hour_workingday_fallbacks_use_fold_train_levels(fold_data):
    X_train, y_train, X_valid, y_valid, metadata = fold_data
    result = evaluate_baseline_fold("fold_1", X_train, y_train, X_valid, y_valid, metadata)
    preds = {frame.method.iloc[0]: frame for frame in result["oof_frames"]}
    assert np.allclose(preds["hourly_mean"].prediction.to_numpy(), [20, 25, 30, 25])
    assert np.allclose(preds["hour_workingday_mean"].prediction.to_numpy(), [20, 25, 30, 25])
    assert preds["hourly_mean"].prediction_source.tolist() == ["hourly_profile", "fallback_global_mean", "hourly_profile", "fallback_global_mean"]
    assert preds["hour_workingday_mean"].prediction_source.tolist() == ["hour_workingday_profile", "fallback_global_mean", "fallback_hourly_mean", "fallback_global_mean"]


def test_fallback_diagnostics_do_not_count_global_definition_as_fallback(fold_data):
    X_train, y_train, X_valid, y_valid, metadata = fold_data
    result = evaluate_baseline_fold("fold_1", X_train, y_train, X_valid, y_valid, metadata)
    rows = {row["method"]: row for row in result["fallback_rows"]}
    assert rows["global_mean"]["fallback_count"] == 0
    assert rows["global_mean"]["direct_prediction_count"] == 4
    assert rows["hourly_mean"]["global_fallback_count"] == 2
    assert rows["hour_workingday_mean"]["hourly_fallback_count"] == 1
    assert rows["hour_workingday_mean"]["global_fallback_count"] == 2


def test_fold_metrics_match_metrics_module(fold_data):
    X_train, y_train, X_valid, y_valid, metadata = fold_data
    result = evaluate_baseline_fold("fold_1", X_train, y_train, X_valid, y_valid, metadata)
    for row, frame in zip(result["metric_rows"], result["oof_frames"], strict=True):
        expected = calculate_regression_metrics(frame.actual, frame.prediction)
        assert row["mae"] == pytest.approx(expected["mae"])
        assert row["rmse"] == pytest.approx(expected["rmse"])
        assert row["r2"] == pytest.approx(expected["r2"])


def test_baseline_cv_does_not_mutate_inputs(fold_data):
    X_train, y_train, X_valid, y_valid, metadata = fold_data
    originals = [x.copy(deep=True) for x in (X_train, y_train, X_valid, y_valid)]
    evaluate_baseline_fold("fold_1", X_train, y_train, X_valid, y_valid, metadata)
    for value, original in zip((X_train, y_train, X_valid, y_valid), originals, strict=True):
        pd.testing.assert_frame_equal(value, original) if isinstance(value, pd.DataFrame) else pd.testing.assert_series_equal(value, original)


@pytest.mark.parametrize("bad_columns", [["hr"], ["workingday", "hr"], ["hr", "workingday", "cnt"]])
def test_rejects_input_schema_that_is_not_calendar_only(fold_data, bad_columns):
    X_train, y_train, X_valid, y_valid, metadata = fold_data
    bad_train = X_train.copy()
    bad_validation = X_valid.copy()
    if "cnt" in bad_columns:
        bad_train["cnt"] = y_train.to_numpy()
        bad_validation["cnt"] = y_valid.to_numpy()
    with pytest.raises(ValueError, match="hr and workingday"):
        evaluate_baseline_fold("fold_1", bad_train[bad_columns], y_train, bad_validation[bad_columns], y_valid, metadata)


def test_rejects_misaligned_target_index(fold_data):
    X_train, y_train, X_valid, y_valid, metadata = fold_data
    with pytest.raises(ValueError, match="index alignment"):
        evaluate_baseline_fold("fold_1", X_train, y_train, X_valid, y_valid.reset_index(drop=True), metadata)


@pytest.mark.parametrize("bad_target", [[10.0, 20.0, float("nan"), 40.0], [10.0, 20.0, float("inf"), 40.0], [10.0, 20.0, -1.0, 40.0]])
def test_rejects_invalid_fold_train_targets(fold_data, bad_target):
    X_train, y_train, X_valid, y_valid, metadata = fold_data
    y_train = pd.Series(bad_target, index=y_train.index)
    with pytest.raises(ValueError, match="y_train"):
        evaluate_baseline_fold("fold_1", X_train, y_train, X_valid, y_valid, metadata)


def test_rejects_fold_chronology_violation(fold_data):
    X_train, y_train, X_valid, y_valid, metadata = fold_data
    X_valid.index = pd.date_range("2011-01-01 02:00", periods=4, freq="h")
    y_valid.index = X_valid.index
    with pytest.raises(ValueError, match="end before"):
        evaluate_baseline_fold("fold_1", X_train, y_train, X_valid, y_valid, metadata)


def test_profiles_reconcile_fold_train_sum(fold_data):
    X_train, y_train, X_valid, y_valid, metadata = fold_data
    result = evaluate_baseline_fold("fold_1", X_train, y_train, X_valid, y_valid, metadata)
    result["fold_id"] = "fold_1"; result["train_y"] = y_train
    global_profile, hourly, interaction = _make_profiles([result])
    assert global_profile.loc[0, "target_sum"] == pytest.approx(y_train.sum())
    assert hourly.train_count.sum() == len(y_train)
    assert interaction.train_count.sum() == len(y_train)
    assert hourly.train_count.mul(hourly.hourly_mean.fillna(0)).sum() == pytest.approx(y_train.sum())


def test_summary_uses_population_sd_and_true_pooled_metrics(fold_data):
    X_train, y_train, X_valid, y_valid, metadata = fold_data
    result = evaluate_baseline_fold("fold_1", X_train, y_train, X_valid, y_valid, metadata)
    fold = pd.DataFrame(result["metric_rows"])
    oof = pd.concat(result["oof_frames"], ignore_index=True)
    summary = _aggregate_metrics(fold, oof)
    assert len(summary) == 3
    for row in summary.itertuples():
        method_rows = fold.loc[fold.method == row.method]
        method_oof = oof.loc[oof.method == row.method]
        assert row.std_fold_mae == pytest.approx(np.std(method_rows.mae, ddof=0))
        assert row.pooled_oof_mae == pytest.approx(calculate_regression_metrics(method_oof.actual, method_oof.prediction)["mae"])
        assert row.total_oof_samples == 4


def test_improvement_sign_and_reference_target_are_consistent(fold_data):
    X_train, y_train, X_valid, y_valid, metadata = fold_data
    result = evaluate_baseline_fold("fold_1", X_train, y_train, X_valid, y_valid, metadata)
    fold = pd.DataFrame(result["metric_rows"])
    oof = pd.concat(result["oof_frames"], ignore_index=True)
    summary = _aggregate_metrics(fold, oof)
    improvements = _improvement_table(fold, summary)
    assert len(improvements) == 9
    assert np.allclose(improvements.improvement_pct, (improvements.reference_mae-improvements.candidate_mae)/improvements.reference_mae*100)
    target = _reference_targets(summary)
    hourly_mean_mae = summary.set_index("method").loc["hourly_mean", "mean_fold_mae"]
    assert target.loc[target.aggregation_scope == "mean_fold_mae", "target_mae"].iloc[0] == pytest.approx(hourly_mean_mae*0.8)


def test_observation_regeneration_preserves_student_text(tmp_path, fold_data):
    X_train, y_train, X_valid, y_valid, metadata = fold_data
    result = evaluate_baseline_fold("fold_1", X_train, y_train, X_valid, y_valid, metadata)
    result["fold_id"] = "fold_1"; result["train_y"] = y_train
    global_profile, hourly, interaction = _make_profiles([result])
    oof = pd.concat(result["oof_frames"], ignore_index=True)
    fold = pd.DataFrame(result["metric_rows"])
    summary = _aggregate_metrics(fold, oof)
    improvements = _improvement_table(fold, summary)
    fallback = pd.DataFrame(result["fallback_rows"])
    path = tmp_path / "observations.csv"
    old = _observations(summary, improvements, fallback, path)
    old.loc[0, "student_observation"] = "Nhóm đã nhập nhận định"
    old.loc[0, "student_review_status"] = "REVIEWED"
    old.to_csv(path, index=False)
    updated = _observations(summary, improvements, fallback, path)
    assert updated.loc[0, "student_observation"] == "Nhóm đã nhập nhận định"
    assert updated.loc[0, "student_review_status"] == "REVIEWED"


def test_default_entrypoint_does_not_run_cv(capsys):
    assert main([]) == 0
    assert "no fit was performed" in capsys.readouterr().out


def test_module_has_no_test_split_loader_or_ml_model_imports():
    path = Path(__file__).parents[1] / "src" / "baseline_cv.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
    assert "src.data_splitting" not in imported
    assert not any(name.startswith(("src.linear_regression", "src.random_forest", "src.gradient_boosting")) for name in imported)


def test_summary_and_prediction_json_values_are_strictly_serializable(fold_data):
    X_train, y_train, X_valid, y_valid, metadata = fold_data
    result = evaluate_baseline_fold("fold_1", X_train, y_train, X_valid, y_valid, metadata)
    json.dumps(result["metric_rows"], allow_nan=False)
