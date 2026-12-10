"""Synthetic tests for the initial Random Forest module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from sklearn.base import clone

from src.data_splitting import FEATURE_ORDER
from src.random_forest_model import (
    DEFAULT_RANDOM_FOREST_PARAMS,
    build_random_forest_pipeline,
    evaluate_random_forest,
    fit_random_forest,
    predict_random_forest_with_diagnostics,
    validate_random_forest_inputs,
)


def _synthetic_features(rows: int = 36, *, start: int = 0) -> pd.DataFrame:
    """Return a small valid raw-schema fixture, never used as study output."""
    idx = pd.Index(np.arange(start, start + rows), name="fixture_row")
    return pd.DataFrame(
        {
            "season": np.resize([1, 2, 3, 4], rows),
            "mnth": np.resize(np.arange(1, 13), rows),
            "hr": np.arange(rows) % 24,
            "holiday": (np.arange(rows) % 11 == 0).astype(int),
            "weekday": np.arange(rows) % 7,
            "workingday": (np.arange(rows) % 7 < 5).astype(int),
            "weathersit": np.resize([1, 2, 3, 4], rows),
            "temp": np.linspace(0.05, 0.95, rows),
            "atemp": np.linspace(0.1, 0.9, rows),
            "hum": np.linspace(0.2, 0.8, rows),
            "windspeed": np.linspace(0.0, 0.4, rows),
        },
        index=idx,
    ).loc[:, list(FEATURE_ORDER)]


def _synthetic_target(X: pd.DataFrame) -> pd.Series:
    values = 8.0 + X["hr"].to_numpy(dtype=float) * 1.7 + X["temp"].to_numpy(dtype=float) * 15.0
    return pd.Series(values, index=X.index, name="cnt")


def test_factory_builds_fresh_cloneable_unfitted_pipeline_with_expected_defaults() -> None:
    first = build_random_forest_pipeline()
    second = build_random_forest_pipeline()
    estimator = first.named_steps["regressor"]
    assert isinstance(first, Pipeline)
    assert isinstance(estimator, RandomForestRegressor)
    actual_params = estimator.get_params(deep=False)
    assert {key: actual_params[key] for key in DEFAULT_RANDOM_FOREST_PARAMS} == DEFAULT_RANDOM_FOREST_PARAMS
    assert first is not second
    assert first.named_steps["preprocessing"] is not second.named_steps["preprocessing"]
    assert isinstance(clone(first), Pipeline)
    with pytest.raises(NotFittedError):
        check_is_fitted(first)


def test_tree_preprocessing_uses_passthrough_numeric_and_sparse_fit() -> None:
    X = _synthetic_features()
    y = _synthetic_target(X)
    pipeline = fit_random_forest(X, y, estimator_params={"n_estimators": 6, "n_jobs": 1})
    preprocessing = pipeline.named_steps["preprocessing"]
    column_transformer = preprocessing.named_steps["column_transformer"]
    numerical_branch = next(item for item in column_transformer.transformers if item[0] == "numerical")
    transformed = preprocessing.transform(X)
    assert numerical_branch[1] == "passthrough"
    assert sparse.issparse(transformed)
    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] == len(pipeline.named_steps["regressor"].feature_importances_)
    check_is_fitted(pipeline)


def test_fit_is_independent_and_does_not_mutate_synthetic_inputs() -> None:
    X = _synthetic_features()
    y = _synthetic_target(X)
    X_before, y_before = X.copy(deep=True), y.copy(deep=True)
    first = fit_random_forest(X, y, estimator_params={"n_estimators": 5, "n_jobs": 1})
    second = fit_random_forest(X, y, estimator_params={"n_estimators": 5, "n_jobs": 1})
    assert first is not second
    assert first.named_steps["regressor"] is not second.named_steps["regressor"]
    pd.testing.assert_frame_equal(X, X_before)
    pd.testing.assert_series_equal(y, y_before)


@pytest.mark.parametrize("bad_column", ["cnt", "casual", "registered", "instant", "yr", "dteday", "timestamp"])
def test_validator_rejects_forbidden_and_invalid_schema_columns(bad_column: str) -> None:
    X = _synthetic_features(8)
    X[bad_column] = 0
    with pytest.raises(ValueError):
        validate_random_forest_inputs(X)


def test_validator_checks_target_index_domain_and_nonfinite_values() -> None:
    X = _synthetic_features(8)
    y = _synthetic_target(X)
    with pytest.raises(ValueError, match="Index"):
        validate_random_forest_inputs(X, y.set_axis(np.arange(100, 108)))
    negative = y.copy()
    negative.iloc[0] = -1
    with pytest.raises(ValueError, match="không được âm"):
        validate_random_forest_inputs(X, negative)
    nonfinite = y.copy()
    nonfinite.iloc[0] = np.inf
    with pytest.raises(ValueError, match="Infinity"):
        validate_random_forest_inputs(X, nonfinite)
    with pytest.raises(ValueError, match="Thiếu"):
        validate_random_forest_inputs(X.drop(columns="temp"))


def test_predict_preserves_index_clips_and_does_not_refit_or_mutate(monkeypatch: pytest.MonkeyPatch) -> None:
    X = _synthetic_features(12, start=50)
    y = _synthetic_target(X)
    pipeline = fit_random_forest(X, y, estimator_params={"n_estimators": 5, "n_jobs": 1})
    X_before = X.copy(deep=True)
    estimator = pipeline.named_steps["regressor"]
    fitted_trees = tuple(estimator.estimators_)
    original_predict = pipeline.predict
    calls = {"fit": 0, "predict": 0}
    original_fit = pipeline.fit

    def fit_spy(*args: object, **kwargs: object) -> Pipeline:
        calls["fit"] += 1
        return original_fit(*args, **kwargs)

    def predict_spy(values: pd.DataFrame) -> np.ndarray:
        calls["predict"] += 1
        # Inject one negative value only to exercise the shared clipping contract.
        predictions = np.asarray(original_predict(values), dtype=float)
        predictions[0] = -1.25
        return predictions

    monkeypatch.setattr(pipeline, "fit", fit_spy)
    monkeypatch.setattr(pipeline, "predict", predict_spy)
    result = predict_random_forest_with_diagnostics(pipeline, X)
    assert calls == {"fit": 0, "predict": 1}
    assert result["raw_prediction"].index.equals(X.index)
    assert result["clipped_prediction"].index.equals(X.index)
    assert result["raw_prediction"].iloc[0] == pytest.approx(-1.25)
    assert result["clipped_prediction"].iloc[0] == 0.0
    assert np.isfinite(result["raw_prediction"]).all()
    assert result["diagnostics"]["negative_prediction_count"] == 1
    assert result["diagnostics"]["negative_prediction_pct"] == pytest.approx(100.0 / len(X))
    assert result["diagnostics"]["changed_prediction_count"] == 1
    assert tuple(estimator.estimators_) == fitted_trees
    pd.testing.assert_frame_equal(X, X_before)


def test_predict_rejects_unfitted_pipeline_and_invalid_X() -> None:
    X = _synthetic_features(6)
    with pytest.raises(NotFittedError):
        predict_random_forest_with_diagnostics(build_random_forest_pipeline(), X)
    fitted = fit_random_forest(X, _synthetic_target(X), estimator_params={"n_estimators": 4, "n_jobs": 1})
    with pytest.raises(ValueError, match="Schema"):
        predict_random_forest_with_diagnostics(fitted, X.drop(columns="hr"))
    with pytest.raises(ValueError, match="rỗng"):
        predict_random_forest_with_diagnostics(fitted, X.iloc[:0])


def test_predict_handles_valid_category_unseen_in_fit() -> None:
    X = _synthetic_features(24)
    train = X.loc[X["season"] != 4]
    y_train = _synthetic_target(train)
    unseen = X.loc[X["season"] == 4].iloc[:2]
    pipeline = fit_random_forest(train, y_train, estimator_params={"n_estimators": 4, "n_jobs": 1})
    result = predict_random_forest_with_diagnostics(pipeline, unseen)
    encoder = pipeline.named_steps["preprocessing"].named_steps["column_transformer"].named_transformers_["categorical"]
    assert 4 not in encoder.categories_[0]
    assert len(result["raw_prediction"]) == len(unseen)


def test_evaluate_reuses_metrics_and_rejects_test_or_misalignment() -> None:
    index = pd.Index([21, 22, 23, 24], name="fixture_row")
    actual = pd.Series([10.0, 20.0, 30.0, 40.0], index=index, name="cnt")
    raw = pd.Series([-5.0, 18.0, 35.0, 42.0], index=index)
    clipped = pd.Series([0.0, 18.0, 35.0, 42.0], index=index)
    result = evaluate_random_forest(actual, raw, clipped, split="validation")
    assert result["raw_metrics"] == calculate_metrics_for_test(actual, raw)
    assert result["clipped_metrics"] == calculate_metrics_for_test(actual, clipped)
    with pytest.raises(ValueError, match="train hoặc validation"):
        evaluate_random_forest(actual, raw, clipped, split="test")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Index"):
        evaluate_random_forest(actual, raw.set_axis([1, 2, 3, 4]), clipped, split="train")


def calculate_metrics_for_test(y_true: pd.Series, y_pred: pd.Series) -> dict[str, object]:
    """Independent hand-check helper for the synthetic regression fixture."""
    residual = y_true.to_numpy(dtype=float) - y_pred.to_numpy(dtype=float)
    mae = float(np.abs(residual).mean())
    rmse = float(np.sqrt(np.square(residual).mean()))
    r2 = float(1.0 - np.square(residual).sum() / np.square(y_true.to_numpy() - y_true.mean()).sum())
    return {"n_samples": len(y_true), "mae": mae, "rmse": rmse, "r2": r2, "r2_status": "defined"}


def test_reproducibility_for_same_fixture_and_random_state() -> None:
    X = _synthetic_features(20)
    y = _synthetic_target(X)
    params = {"n_estimators": 5, "n_jobs": 1, "random_state": 42}
    first = fit_random_forest(X, y, estimator_params=params)
    second = fit_random_forest(X, y, estimator_params=params)
    np.testing.assert_allclose(first.predict(X), second.predict(X), rtol=0.0, atol=1e-12)
