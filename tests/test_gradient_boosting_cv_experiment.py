import numpy as np
import pandas as pd
import pytest

from src import gradient_boosting_cv_experiment as experiment
from src.gradient_boosting_cv import REFERENCE_PARAMS


def test_reference_configuration_is_frozen_and_explicit():
    assert experiment._configuration() == {**REFERENCE_PARAMS, "warm_start": False}


def test_timestamp_builder_uses_calendar_date_and_hour_not_row_identifier():
    frame = pd.DataFrame({"dteday": ["2011-01-01", "2011-01-01"], "hr": [0, 1]})
    actual = experiment._timestamp_from_train_frame(frame)
    assert actual.tolist() == [pd.Timestamp("2011-01-01 00:00"), pd.Timestamp("2011-01-01 01:00")]


def test_timestamp_builder_rejects_duplicate_or_reordered_timestamps():
    duplicate = pd.DataFrame({"dteday": ["2011-01-01"] * 2, "hr": [0, 0]})
    reordered = pd.DataFrame({"dteday": ["2011-01-01"] * 2, "hr": [1, 0]})
    with pytest.raises(ValueError):
        experiment._timestamp_from_train_frame(duplicate)
    with pytest.raises(ValueError):
        experiment._timestamp_from_train_frame(reordered)


def test_reference_alignment_rejects_duplicate_keys_and_actual_mismatch():
    current = pd.DataFrame({"fold_id": ["fold_1"], "timestamp": [pd.Timestamp("2011-01-01")],
                            "actual": [10.0], "row_identifier": [0]})
    reference = pd.DataFrame({"fold_id": ["fold_1"], "timestamp": [pd.Timestamp("2011-01-01")],
                              "actual": [11.0], "prediction": [9.0]})
    with pytest.raises(RuntimeError, match="actual values differ"):
        experiment._align_reference(current, reference, label="synthetic", prediction_column="unused",
                                    expected_reference_prediction="prediction")
    duplicated = pd.concat([reference, reference], ignore_index=True)
    with pytest.raises(RuntimeError, match="duplicate"):
        experiment._align_reference(current, duplicated, label="synthetic", prediction_column="unused",
                                    expected_reference_prediction="prediction")


def test_default_entrypoint_does_not_load_data_or_fit(monkeypatch, capsys):
    monkeypatch.setattr(experiment, "run_reference_cv", lambda: pytest.fail("unexpected research run"))
    experiment.main([])
    assert "no research data loaded" in capsys.readouterr().out


def test_summary_distinguishes_mean_fold_and_pooled_metrics():
    oof = pd.DataFrame({"fold_id": ["fold_1", "fold_1", "fold_2"],
                        "actual": [0.0, 4.0, 100.0],
                        "raw_prediction": [0.0, 0.0, 100.0],
                        "clipped_prediction": [0.0, 0.0, 100.0]})
    summary = experiment._summarize(oof)
    clipped = next(row for row in summary if row["prediction_type"] == "clipped")
    fold_mae = [2.0, 0.0]
    assert clipped["mean_fold_mae"] == pytest.approx(np.mean(fold_mae))
    assert clipped["pooled_oof_mae"] == pytest.approx(4.0 / 3.0)
    assert clipped["std_fold_mae"] == pytest.approx(np.std(fold_mae, ddof=0))


def test_comparison_includes_unweighted_mean_fold_and_pooled_scopes():
    frame = pd.DataFrame({
        "fold_id": ["fold_1", "fold_1", "fold_2"],
        "actual": [0.0, 10.0, 100.0],
        "clipped_prediction": [2.0, 8.0, 90.0],
        "global_mean_prediction": [5.0, 5.0, 50.0],
        "hourly_mean_prediction": [3.0, 7.0, 80.0],
        "hour_workingday_mean_prediction": [1.0, 9.0, 95.0],
        "linear_regression_clipped_prediction": [4.0, 6.0, 85.0],
        "random_forest_reference_clipped_prediction": [4.0, 6.0, 85.0],
        "random_forest_tuned_clipped_prediction": [4.0, 6.0, 85.0],
    })
    baseline_rows, model_rows, _ = experiment._compare_methods(frame)
    assert {row["fold_id"] for row in baseline_rows} >= {"mean_fold", "pooled_oof"}
    assert {row["fold_id"] for row in model_rows} >= {"mean_fold", "pooled_oof"}
    global_mean = next(row for row in baseline_rows if row["reference_method"] == "Global Mean" and row["fold_id"] == "mean_fold")
    assert global_mean["scope"] == "unweighted mean of fold validation MAEs"
