"""Random Forest regressor helpers for the initial BikeSharingForecast experiment.

The module entry point is an inventory/status check only. It does not load the
research dataset or fit, predict, or evaluate a research model.
"""

from __future__ import annotations

import sys
import argparse
from typing import Any, Literal, Mapping

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.linear_regression_model import (
    clip_nonnegative_predictions,
    validate_model_inputs,
)
from src.metrics import calculate_regression_metrics, validate_regression_inputs
from src.preprocessing_pipeline import create_tree_preprocessing_pipeline

EvaluationSplit = Literal["train", "validation"]

DEFAULT_RANDOM_FOREST_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "criterion": "squared_error",
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": 1.0,
    "bootstrap": True,
    "random_state": 42,
    "n_jobs": 2,
}


def validate_random_forest_inputs(
    X: pd.DataFrame,
    y: pd.Series | None = None,
) -> dict[str, Any]:
    """Validate the project's original 11-column input and optional target.

    This delegates to the already-tested Linear Regression input validator;
    its checks are model-independent and do not mutate or reorder the inputs.
    """
    return validate_model_inputs(X, y)


def build_random_forest_pipeline(
    *,
    estimator_params: Mapping[str, Any] | None = None,
) -> Pipeline:
    """Create a fresh, unfitted tree-preprocessing + Random Forest Pipeline.

    ``estimator_params`` is an optional override intended for small synthetic
    tests (for example, fewer trees). With no override the initial experiment
    configuration is 100 trees, random_state=42, and n_jobs=2.
    """
    params = DEFAULT_RANDOM_FOREST_PARAMS.copy()
    if estimator_params is not None:
        params.update(dict(estimator_params))
    preprocessing = create_tree_preprocessing_pipeline()
    estimator = RandomForestRegressor(**params)
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("regressor", estimator),
        ]
    )


def fit_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    estimator_params: Mapping[str, Any] | None = None,
) -> Pipeline:
    """Validate and fit a new Random Forest Pipeline on the supplied train data.

    Callers are responsible for passing only the training partition. The
    function accepts no validation/test inputs and never uses target in feature
    engineering or preprocessing.
    """
    validate_random_forest_inputs(X_train, y_train)
    pipeline = build_random_forest_pipeline(estimator_params=estimator_params)
    pipeline.fit(X_train, y_train)
    return pipeline


def predict_random_forest_with_diagnostics(
    pipeline: Pipeline,
    X: pd.DataFrame,
) -> dict[str, Any]:
    """Predict without fitting, preserve X's index, clip at zero, and summarize.

    Returns raw/clipped pandas Series plus diagnostics. Predictions are kept at
    full precision; the shared project clipping helper is reused.
    """
    if not isinstance(pipeline, Pipeline):
        raise TypeError("pipeline phải là sklearn Pipeline.")
    validate_random_forest_inputs(X)
    check_is_fitted(pipeline)
    raw_values = np.asarray(pipeline.predict(X), dtype=np.float64)
    if raw_values.ndim != 1:
        raise ValueError("Prediction phải là vector một chiều.")
    if raw_values.size != len(X):
        raise ValueError("Số prediction phải bằng số dòng X.")
    if not np.isfinite(raw_values).all():
        raise ValueError("Prediction chứa NaN hoặc Infinity.")

    clipped_values = clip_nonnegative_predictions(raw_values)
    raw = pd.Series(raw_values.copy(), index=X.index, name="raw_prediction")
    clipped = pd.Series(clipped_values.copy(), index=X.index, name="clipped_prediction")
    negative_count = int(np.count_nonzero(raw_values < 0.0))
    diagnostics = {
        "n_samples": int(raw_values.size),
        "negative_prediction_count": negative_count,
        "negative_prediction_pct": float(negative_count * 100.0 / raw_values.size),
        "raw_prediction_min": float(raw_values.min()),
        "raw_prediction_max": float(raw_values.max()),
        "raw_prediction_mean": float(raw_values.mean()),
        "clipped_prediction_min": float(clipped_values.min()),
        "clipped_prediction_max": float(clipped_values.max()),
        "clipped_prediction_mean": float(clipped_values.mean()),
        "changed_prediction_count": int(np.count_nonzero(raw_values != clipped_values)),
    }
    return {"raw_prediction": raw, "clipped_prediction": clipped, "diagnostics": diagnostics}


def evaluate_random_forest(
    y_true: pd.Series,
    raw_prediction: pd.Series,
    clipped_prediction: pd.Series,
    *,
    split: EvaluationSplit,
) -> dict[str, Any]:
    """Evaluate raw and clipped predictions with the shared regression metrics.

    Test evaluation is intentionally rejected in this initial modeling stage.
    Metrics retain full precision, and undefined R² follows ``src.metrics``.
    """
    if split not in ("train", "validation"):
        raise ValueError("Random Forest chỉ cho phép metric trên train hoặc validation ở giai đoạn này.")
    if not all(isinstance(value, pd.Series) for value in (y_true, raw_prediction, clipped_prediction)):
        raise TypeError("y_true và hai prediction phải là pandas Series.")
    if not (
        y_true.index.equals(raw_prediction.index)
        and y_true.index.equals(clipped_prediction.index)
    ):
        raise ValueError("Index của y_true, raw và clipped prediction phải khớp.")

    actual, raw_values = validate_regression_inputs(y_true, raw_prediction)
    clipped_actual, clipped_values = validate_regression_inputs(y_true, clipped_prediction)
    if (actual < 0.0).any():
        raise ValueError("Target y_true = cnt không được âm.")
    if (clipped_values < 0.0).any():
        raise ValueError("clipped_prediction không được âm.")
    expected_clipped = clip_nonnegative_predictions(raw_values)
    if not np.array_equal(clipped_values, expected_clipped):
        raise ValueError("clipped_prediction phải bằng max(raw_prediction, 0).")

    return {
        "split": split,
        "n_samples": int(actual.size),
        "raw_metrics": calculate_regression_metrics(actual, raw_values),
        "clipped_metrics": calculate_regression_metrics(clipped_actual, clipped_values),
        "clipping_policy_status": "shared_project_policy; academic review remains separate",
    }


def main(argv: list[str] | None = None) -> None:
    """Show module status, or explicitly run the first research experiment."""
    parser = argparse.ArgumentParser(description="Random Forest BikeSharingForecast")
    parser.add_argument(
        "--run-experiment",
        action="store_true",
        help="Fit once on train and evaluate train/validation; test remains untouched.",
    )
    args = parser.parse_args(argv)
    if args.run_experiment:
        from src.random_forest_reporting import run_random_forest_experiment

        report = run_random_forest_experiment()
        print("Random Forest experiment completed; test was not evaluated.")
        print(f"Train/validation transformed features: {report['transformed_feature_count']}")
        print(f"Artifacts: {len(report['artifacts'])} files under outputs/models/random_forest/")
        print(f"Training report: {report['artifacts'][-1]}")
        return

    pipeline = build_random_forest_pipeline()
    estimator = pipeline.named_steps["regressor"]
    print("Random Forest module is available; no research dataset was loaded or fitted.")
    print(f"Initial estimator configuration: {estimator.get_params(deep=False)}")
    print("Synthetic unit tests cover fit, predict diagnostics, evaluation, and reproducibility.")
    print("Research-model training and test evaluation have not been performed in this phase.")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
