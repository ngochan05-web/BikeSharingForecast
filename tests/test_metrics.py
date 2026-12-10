"""Tests for regression metric validation and definitions."""

import numpy as np
import pandas as pd
import pytest

from src.metrics import calculate_mae_improvement, calculate_regression_metrics


def test_regression_metrics_match_known_values() -> None:
    result = calculate_regression_metrics([1, 2, 3], [2, 2, 1])
    assert result["n_samples"] == 3
    assert result["mae"] == pytest.approx(1.0)
    assert result["rmse"] == pytest.approx(np.sqrt(5 / 3))
    assert result["r2"] == pytest.approx(-1.5)


def test_perfect_predictions_have_r2_one() -> None:
    result = calculate_regression_metrics([2, 4, 8], [2, 4, 8])
    assert result["r2"] == pytest.approx(1.0)
    assert result["mae"] == 0


@pytest.mark.parametrize("actual", [[5], [3, 3, 3]])
def test_r2_is_explicitly_undefined_for_one_or_constant_target(actual: list[int]) -> None:
    result = calculate_regression_metrics(actual, [0] * len(actual))
    assert result["r2"] is None
    assert "undefined" in result["r2_status"]


def test_misaligned_series_are_rejected() -> None:
    with pytest.raises(ValueError, match="index"):
        calculate_regression_metrics(pd.Series([1, 2], index=[0, 1]), pd.Series([1, 2], index=[1, 2]))


@pytest.mark.parametrize(
    "actual,predicted",
    [([], []), ([1, 2], [1]), ([[1], [2]], [1, 2]), ([1, np.nan], [1, 2]), ([1, 2], [1, np.inf])],
)
def test_invalid_metric_inputs_are_rejected(actual: object, predicted: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        calculate_regression_metrics(actual, predicted)


def test_mae_improvement_sign_and_zero_reference() -> None:
    assert calculate_mae_improvement(10, 8)["improvement_pct"] == pytest.approx(20)
    assert calculate_mae_improvement(10, 12)["improvement_pct"] == pytest.approx(-20)
    assert calculate_mae_improvement(0, 1)["improvement_pct"] is None


def test_metrics_do_not_mutate_inputs() -> None:
    actual = pd.Series([1.25, 2.5, 4.0])
    predicted = pd.Series([1.0, 2.0, 3.0])
    actual_before, predicted_before = actual.copy(), predicted.copy()
    calculate_regression_metrics(actual, predicted)
    pd.testing.assert_series_equal(actual, actual_before)
    pd.testing.assert_series_equal(predicted, predicted_before)
