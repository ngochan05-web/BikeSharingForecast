"""Synthetic-only tests for the initial Gradient Boosting module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import warnings
from scipy import sparse
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.data_splitting import FEATURE_ORDER
from src.gradient_boosting_model import (
    CRITERION_COMPATIBILITY_NOTE,
    DEFAULT_GRADIENT_BOOSTING_PARAMS,
    build_gradient_boosting_pipeline,
    evaluate_gradient_boosting,
    fit_gradient_boosting,
    predict_gradient_boosting_with_diagnostics,
    validate_gradient_boosting_inputs,
)


def _synthetic_features(rows: int = 36, *, start: int = 0) -> pd.DataFrame:
    """Valid raw-schema synthetic fixture; never used as research evidence."""
    index = pd.Index(np.arange(start, start + rows), name="fixture_row")
    values = np.arange(rows)
    return pd.DataFrame(
        {
            "season": np.resize([1, 2, 3, 4], rows),
            "mnth": np.resize(np.arange(1, 13), rows),
            "hr": values % 24,
            "holiday": (values % 11 == 0).astype(int),
            "weekday": values % 7,
            "workingday": (values % 7 < 5).astype(int),
            "weathersit": np.resize([1, 2, 3, 4], rows),
            "temp": np.linspace(0.05, 0.95, rows),
            "atemp": np.linspace(0.1, 0.9, rows),
            "hum": np.linspace(0.2, 0.8, rows),
            "windspeed": np.linspace(0.0, 0.4, rows),
        },
        index=index,
    ).loc[:, list(FEATURE_ORDER)]


def _synthetic_target(X: pd.DataFrame) -> pd.Series:
    values = 8.0 + X["hr"].to_numpy(dtype=float) * 1.7 + X["temp"].to_numpy(dtype=float) * 15
    return pd.Series(values, index=X.index, name="cnt")


SMALL_PARAMS = {"n_estimators": 5, "max_depth": 2}


def test_factory_returns_fresh_cloneable_unfitted_pipeline_with_defaults() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = build_gradient_boosting_pipeline()
    assert not [warning for warning in caught if issubclass(warning.category, FutureWarning)]
    second = build_gradient_boosting_pipeline()
    estimator = first.named_steps["regressor"]
    assert isinstance(first, Pipeline)
    assert isinstance(estimator, GradientBoostingRegressor)
    actual = estimator.get_params(deep=False)
    assert {key: actual[key] for key in DEFAULT_GRADIENT_BOOSTING_PARAMS} == DEFAULT_GRADIENT_BOOSTING_PARAMS
    assert "criterion" not in DEFAULT_GRADIENT_BOOSTING_PARAMS
    assert "friedman_mse" in CRITERION_COMPATIBILITY_NOTE
    assert first is not second
    assert first.named_steps["preprocessing"] is not second.named_steps["preprocessing"]
    cloned = clone(first)
    assert isinstance(cloned, Pipeline)
    with pytest.raises(NotFittedError):
        check_is_fitted(first)


def test_factory_rejects_deprecated_criterion_override() -> None:
    with pytest.raises(ValueError, match="deprecated"):
        build_gradient_boosting_pipeline(estimator_params={"criterion": "friedman_mse"})


def test_tree_preprocessing_is_passthrough_and_sparse_input_fits() -> None:
    X = _synthetic_features()
    y = _synthetic_target(X)
    pipeline = fit_gradient_boosting(X, y, estimator_params=SMALL_PARAMS)
    preprocessing = pipeline.named_steps["preprocessing"]
    transformer = preprocessing.named_steps["column_transformer"]
    numerical = next(item for item in transformer.transformers if item[0] == "numerical")
    transformed = preprocessing.transform(X)
    assert numerical[1] == "passthrough"
    assert sparse.issparse(transformed)
    assert transformed.shape[0] == len(X)
    check_is_fitted(pipeline)
    predictions = pipeline.predict(X)
    assert predictions.shape == (len(X),)
    assert np.isfinite(predictions).all()


def test_fit_creates_independent_pipelines_and_does_not_mutate_inputs() -> None:
    X = _synthetic_features()
    y = _synthetic_target(X)
    X_before, y_before = X.copy(deep=True), y.copy(deep=True)
    first = fit_gradient_boosting(X, y, estimator_params=SMALL_PARAMS)
    second = fit_gradient_boosting(X.iloc[:24], y.iloc[:24], estimator_params=SMALL_PARAMS)
    assert first is not second
    assert first.named_steps["regressor"] is not second.named_steps["regressor"]
    first_encoder = first.named_steps["preprocessing"].named_steps["column_transformer"].named_transformers_["categorical"]
    second_encoder = second.named_steps["preprocessing"].named_steps["column_transformer"].named_transformers_["categorical"]
    first_engineered = first.named_steps["preprocessing"].named_steps["feature_engineering"].transform(X)
    second_engineered = second.named_steps["preprocessing"].named_steps["feature_engineering"].transform(X.iloc[:24])
    for name, learned in zip(first_encoder.feature_names_in_, first_encoder.categories_, strict=True):
        np.testing.assert_array_equal(learned, np.sort(first_engineered[name].unique()))
    for name, learned in zip(second_encoder.feature_names_in_, second_encoder.categories_, strict=True):
        np.testing.assert_array_equal(learned, np.sort(second_engineered[name].unique()))
    pd.testing.assert_frame_equal(X, X_before)
    pd.testing.assert_series_equal(y, y_before)


@pytest.mark.parametrize("bad_column", ["cnt", "casual", "registered", "instant", "yr", "dteday", "timestamp"])
def test_validator_rejects_leakage_columns(bad_column: str) -> None:
    X = _synthetic_features(8)
    X[bad_column] = 0
    with pytest.raises(ValueError):
        validate_gradient_boosting_inputs(X)


@pytest.mark.parametrize("bad_schema", ["missing", "extra", "reordered"])
def test_validator_rejects_invalid_schema(bad_schema: str) -> None:
    X = _synthetic_features(8)
    if bad_schema == "missing":
        X = X.drop(columns="temp")
    elif bad_schema == "extra":
        X["extra"] = 1
    else:
        X = X.loc[:, list(reversed(X.columns))]
    with pytest.raises(ValueError, match="Schema"):
        validate_gradient_boosting_inputs(X)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_validator_rejects_nonfinite_features(bad_value: float) -> None:
    X = _synthetic_features(8)
    X.loc[X.index[0], "temp"] = bad_value
    with pytest.raises(ValueError, match="NaN|Infinity|thiếu"):
        validate_gradient_boosting_inputs(X)


@pytest.mark.parametrize("invalid_target", ["negative", "nan", "infinity", "misaligned"])
def test_fit_rejects_invalid_targets(invalid_target: str) -> None:
    X = _synthetic_features(8)
    y = _synthetic_target(X)
    if invalid_target == "negative":
        y.iloc[0] = -1
    elif invalid_target == "nan":
        y.iloc[0] = np.nan
    elif invalid_target == "infinity":
        y.iloc[0] = np.inf
    else:
        y.index = y.index + 1000
    with pytest.raises(ValueError):
        fit_gradient_boosting(X, y, estimator_params=SMALL_PARAMS)


def test_predict_rejects_unfitted_pipeline_and_bad_features() -> None:
    X = _synthetic_features(8)
    with pytest.raises(NotFittedError):
        predict_gradient_boosting_with_diagnostics(build_gradient_boosting_pipeline(), X)
    fitted = fit_gradient_boosting(X, _synthetic_target(X), estimator_params=SMALL_PARAMS)
    with pytest.raises(ValueError):
        predict_gradient_boosting_with_diagnostics(fitted, X.drop(columns="temp"))


def test_predict_preserves_index_clips_and_reports_diagnostics_without_refit(monkeypatch: pytest.MonkeyPatch) -> None:
    X = _synthetic_features(12, start=50)
    y = _synthetic_target(X)
    pipeline = fit_gradient_boosting(X, y, estimator_params=SMALL_PARAMS)
    sample = X.iloc[:6].copy(deep=True)
    sample_before = sample.copy(deep=True)
    estimator = pipeline.named_steps["regressor"]
    original_predictions = pipeline.predict(sample).copy()
    synthetic_raw = np.array([-3.2, 0.0, 1.25, 4.0, -1e-9, 7.123456789])
    categories_before = [values.copy() for values in pipeline.named_steps["preprocessing"].named_steps[
        "column_transformer"
    ].named_transformers_["categorical"].categories_]

    def forbidden_fit(*args, **kwargs):
        raise AssertionError("predict must not fit")

    with monkeypatch.context() as patcher:
        patcher.setattr(pipeline, "fit", forbidden_fit)
        patcher.setattr(pipeline, "predict", lambda features: synthetic_raw.copy())
        result = predict_gradient_boosting_with_diagnostics(pipeline, sample)
    pd.testing.assert_index_equal(result["raw_prediction"].index, sample.index)
    pd.testing.assert_index_equal(result["clipped_prediction"].index, sample.index)
    assert np.isfinite(result["raw_prediction"]).all()
    np.testing.assert_array_equal(result["clipped_prediction"], np.maximum(0, result["raw_prediction"]))
    diagnostics = result["diagnostics"]
    assert diagnostics["n_samples"] == len(sample)
    assert diagnostics["negative_prediction_count"] == 2
    assert diagnostics["changed_prediction_count"] == 2
    assert diagnostics["negative_prediction_pct"] == diagnostics["negative_prediction_count"] * 100 / len(sample)
    assert diagnostics["raw_prediction_min"] == pytest.approx(-3.2)
    assert diagnostics["raw_prediction_max"] == pytest.approx(7.123456789)
    assert diagnostics["raw_prediction_mean"] == pytest.approx(float(synthetic_raw.mean()))
    assert diagnostics["clipped_prediction_mean"] == pytest.approx(float(np.maximum(0, synthetic_raw).mean()))
    assert result["raw_prediction"].iloc[2] == 1.25
    check_is_fitted(estimator, attributes=["estimators_"])
    categories_after = pipeline.named_steps["preprocessing"].named_steps[
        "column_transformer"
    ].named_transformers_["categorical"].categories_
    for categories_before_fit, categories_after_predict in zip(
        categories_before, categories_after, strict=True
    ):
        np.testing.assert_array_equal(categories_before_fit, categories_after_predict)
    pd.testing.assert_frame_equal(sample, sample_before)
    np.testing.assert_array_equal(pipeline.predict(sample), original_predictions)


def test_evaluate_reports_raw_and_clipped_metrics_and_rejects_test_or_misalignment() -> None:
    index = pd.Index([4, 5, 6, 7], name="fixture_row")
    actual = pd.Series([10.0, 20.0, 30.0, 40.0], index=index)
    raw = pd.Series([-5.0, 18.0, 35.0, 42.0], index=index)
    clipped = pd.Series([0.0, 18.0, 35.0, 42.0], index=index)
    result = evaluate_gradient_boosting(actual, raw, clipped, split="validation")
    assert result["n_samples"] == 4
    assert result["raw_metrics"]["mae"] == pytest.approx((15 + 2 + 5 + 2) / 4)
    assert result["raw_metrics"]["rmse"] == pytest.approx(np.sqrt((225 + 4 + 25 + 4) / 4))
    assert result["clipped_metrics"]["mae"] == pytest.approx((10 + 2 + 5 + 2) / 4)
    assert result["clipped_metrics"]["r2"] == pytest.approx(1 - 133 / 500)
    with pytest.raises(ValueError, match="train hoặc validation"):
        evaluate_gradient_boosting(actual, raw, clipped, split="test")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Index"):
        evaluate_gradient_boosting(actual, raw, clipped.set_axis([5, 6, 7, 8]), split="train")


@pytest.mark.parametrize("invalid_kind", ["negative_target", "nan_prediction", "infinite_prediction", "wrong_clip"])
def test_evaluate_rejects_invalid_target_or_predictions(invalid_kind: str) -> None:
    index = pd.Index([1, 2, 3], name="fixture_row")
    actual = pd.Series([2.0, 4.0, 6.0], index=index)
    raw = pd.Series([1.0, 4.0, 7.0], index=index)
    clipped = raw.clip(lower=0)
    if invalid_kind == "negative_target":
        actual.iloc[0] = -1.0
    elif invalid_kind == "nan_prediction":
        raw.iloc[0] = np.nan
        clipped = raw.clip(lower=0)
    elif invalid_kind == "infinite_prediction":
        raw.iloc[0] = np.inf
        clipped = raw.clip(lower=0)
    else:
        clipped.iloc[0] = 0.5
    with pytest.raises(ValueError):
        evaluate_gradient_boosting(actual, raw, clipped, split="validation")


def test_fixed_random_state_reproduces_synthetic_predictions() -> None:
    X = _synthetic_features()
    y = _synthetic_target(X)
    first = fit_gradient_boosting(X, y, estimator_params=SMALL_PARAMS)
    second = fit_gradient_boosting(X, y, estimator_params=SMALL_PARAMS)
    np.testing.assert_allclose(first.predict(X), second.predict(X), rtol=0, atol=0)
