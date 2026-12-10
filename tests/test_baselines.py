"""Unit tests for train-only calendar baselines using isolated synthetic rows."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.baselines import (
    GlobalMeanRegressor,
    HourlyMeanRegressor,
    HourWorkingdayMeanRegressor,
    _build_improvement_rows,
    _preserve_observations,
)
from src.metrics import calculate_regression_metrics


@pytest.fixture
def tiny_train() -> tuple[pd.DataFrame, pd.Series]:
    X = pd.DataFrame(
        {"hr": [8, 8, 17, 17], "workingday": [1, 0, 1, 0], "temp": [0.1, 0.2, 0.3, 0.4]},
        index=[10, 11, 12, 13],
    )
    y = pd.Series([10.0, 30.0, 50.0, 70.0], index=X.index, name="cnt")
    return X, y


def test_global_mean_fit_and_prediction(tiny_train: tuple[pd.DataFrame, pd.Series]) -> None:
    X, y = tiny_train
    estimator = GlobalMeanRegressor().fit(X, y)
    assert estimator.global_mean_ == pytest.approx(40)
    assert estimator.predict(X).tolist() == pytest.approx([40] * 4)
    assert estimator.count_fallbacks(X) == 0


def test_improvement_rows_report_the_selected_reference_mae() -> None:
    rows = [
        {"baseline_name": name, "mae": mae}
        for name, mae in (("global_mean", 10.0), ("hourly_mean", 5.0), ("hour_workingday_mean", 4.0))
    ]
    improvements = _build_improvement_rows(rows, rows)
    hourly_reference = next(
        row for row in improvements
        if row["split"] == "train" and row["reference_baseline"] == "hourly_mean"
    )
    assert hourly_reference["reference_mae"] == pytest.approx(5.0)
    assert hourly_reference["candidate_mae"] == pytest.approx(4.0)
    assert hourly_reference["improvement_pct"] == pytest.approx(20.0)


def test_hourly_means_and_global_fallback(tiny_train: tuple[pd.DataFrame, pd.Series]) -> None:
    X, y = tiny_train
    estimator = HourlyMeanRegressor().fit(X, y)
    query = pd.DataFrame({"hr": [8, 17, 12], "workingday": [0, 1, 0], "temp": [0, 0, 0]})
    assert estimator.predict(query).tolist() == pytest.approx([20, 60, 40])
    assert estimator.count_fallbacks(query) == 1


def test_hour_workingday_means_and_two_level_fallback(tiny_train: tuple[pd.DataFrame, pd.Series]) -> None:
    X, y = tiny_train
    estimator = HourWorkingdayMeanRegressor().fit(X, y)
    query = pd.DataFrame({"hr": [8, 12], "workingday": [1, 0], "temp": [0, 0]})
    assert estimator.predict(query).tolist() == pytest.approx([10, 40])
    assert estimator.count_fallbacks(query) == 1
    assert estimator.fallback_level(12, 0) == "global_mean"
    assert estimator.fallback_level(8, 1) == "none"


def test_validation_targets_do_not_change_fitted_training_means(tiny_train: tuple[pd.DataFrame, pd.Series]) -> None:
    X, y = tiny_train
    first = HourWorkingdayMeanRegressor().fit(X, y)
    validation = pd.DataFrame({"hr": [8], "workingday": [1], "temp": [0.0]})
    prediction_before = first.predict(validation).copy()
    fitted_before = dict(first.group_mean_)
    validation_targets = (pd.Series([0.0]), pd.Series([100000.0]))
    # Validation y may change the reported error, but it is never passed into
    # fit or predict, so neither prediction nor fitted means can be updated.
    metric_values = []
    for validation_target in validation_targets:
        prediction_after = first.predict(validation)
        metric_values.append(calculate_regression_metrics(validation_target, prediction_after)["mae"])
        assert prediction_after.tolist() == prediction_before.tolist() == [10.0]
        assert first.group_mean_ == fitted_before
    assert metric_values[0] != metric_values[1]
    assert first.group_mean_[(8, 1)] == pytest.approx(10)


@pytest.mark.parametrize("model", [GlobalMeanRegressor(), HourlyMeanRegressor(), HourWorkingdayMeanRegressor()])
def test_predict_before_fit_fails(model: object, tiny_train: tuple[pd.DataFrame, pd.Series]) -> None:
    X, _ = tiny_train
    with pytest.raises((ValueError, AttributeError)):
        model.predict(X)


@pytest.mark.parametrize("column,value", [("hr", 24), ("hr", -1), ("workingday", 2)])
def test_invalid_calendar_domain_is_rejected(
    tiny_train: tuple[pd.DataFrame, pd.Series], column: str, value: int
) -> None:
    X, y = tiny_train
    X = X.copy()
    X.loc[X.index[0], column] = value
    with pytest.raises(ValueError):
        HourWorkingdayMeanRegressor().fit(X, y)


def test_leakage_columns_and_misaligned_index_are_rejected(tiny_train: tuple[pd.DataFrame, pd.Series]) -> None:
    X, y = tiny_train
    bad = X.assign(casual=0)
    with pytest.raises(ValueError, match="leakage"):
        GlobalMeanRegressor().fit(bad, y)
    with pytest.raises(ValueError, match="[Ii]ndex"):
        GlobalMeanRegressor().fit(X, y.reset_index(drop=True))


def test_estimators_are_cloneable_and_predict_does_not_change_fit_state(
    tiny_train: tuple[pd.DataFrame, pd.Series]
) -> None:
    X, y = tiny_train
    estimator = HourlyMeanRegressor().fit(X, y)
    copied = clone(HourlyMeanRegressor())
    assert not hasattr(copied, "hour_mean_")
    before = dict(estimator.hour_mean_)
    estimator.predict(X)
    assert estimator.hour_mean_ == before


def test_inputs_are_not_mutated_and_predictions_are_float(
    tiny_train: tuple[pd.DataFrame, pd.Series]
) -> None:
    X, y = tiny_train
    X_before, y_before = X.copy(deep=True), y.copy(deep=True)
    prediction = HourlyMeanRegressor().fit(X, y).predict(X)
    pd.testing.assert_frame_equal(X, X_before)
    pd.testing.assert_series_equal(y, y_before)
    assert prediction.dtype == np.float64


def test_observation_register_preserves_student_text_and_status(tmp_path, monkeypatch) -> None:
    import src.baselines as baselines

    destination = tmp_path / "baseline_observations.csv"
    monkeypatch.setattr(baselines, "OBSERVATIONS_PATH", destination)
    initial = [{
        "observation_id": "q1",
        "related_artifact": "baseline_metrics.csv",
        "research_question": "Question",
        "calculated_evidence": "{\"mae\": 3}",
        "limitation": "Use validation only",
    }]
    first = _preserve_observations(initial)
    first.loc[0, "student_observation"] = "Nhóm tự viết nhận định."
    first.loc[0, "review_status"] = "approved_by_group"
    first.to_csv(destination, index=False)
    second = _preserve_observations(initial)
    assert second.loc[0, "student_observation"] == "Nhóm tự viết nhận định."
    assert second.loc[0, "review_status"] == "approved_by_group"
    changed = [dict(initial[0], calculated_evidence="{\"mae\": 4}")]
    third = _preserve_observations(changed)
    assert third.loc[0, "student_observation"] == "Nhóm tự viết nhận định."
    assert third.loc[0, "review_status"] == "pending_re_review"
