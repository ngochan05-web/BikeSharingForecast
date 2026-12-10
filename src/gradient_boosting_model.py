"""Gradient Boosting Regressor helpers for BikeSharingForecast.

The default entry point only reports the available configuration. It never
loads research data or fits a model. Research experiments require a separate,
explicitly reviewed step.
"""

from __future__ import annotations

import sys
import argparse
from typing import Any, Literal, Mapping

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.linear_regression_model import (
    clip_nonnegative_predictions,
    validate_model_inputs,
)
from src.metrics import calculate_regression_metrics, validate_regression_inputs
from src.preprocessing_pipeline import create_tree_preprocessing_pipeline

EvaluationSplit = Literal["train", "validation"]

# ``criterion`` is intentionally omitted: scikit-learn 1.9 deprecates it,
# documents that it has no effect, and says to leave it at the default. That
# default retains the ``friedman_mse`` behavior without emitting a warning.
DEFAULT_GRADIENT_BOOSTING_PARAMS: dict[str, Any] = {
    "loss": "squared_error",
    "learning_rate": 0.1,
    "n_estimators": 100,
    "subsample": 1.0,
    "max_depth": 3,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": None,
    "random_state": 42,
    "n_iter_no_change": None,
}
CRITERION_COMPATIBILITY_NOTE = (
    "criterion='friedman_mse' was omitted because scikit-learn 1.9 marks it "
    "deprecated and ineffective; the documented default behavior is retained."
)


def validate_gradient_boosting_inputs(
    X: pd.DataFrame,
    y: pd.Series | None = None,
) -> dict[str, Any]:
    """Validate the raw 11-feature schema and optional aligned nonnegative target.

    The model-independent validator checks column order, leakage columns,
    numeric finite values, target validity, and index alignment without
    changing either input.
    """
    return validate_model_inputs(X, y)


def build_gradient_boosting_pipeline(
    *,
    estimator_params: Mapping[str, Any] | None = None,
) -> Pipeline:
    """Create a fresh, unfitted tree-preprocessing + Gradient Boosting Pipeline.

    ``estimator_params`` may reduce tree count/depth for small synthetic tests;
    omitted values use the initial experiment configuration. The preprocessing
    remains the existing tree branch (One-Hot plus numerical/binary passthrough).
    """
    params = DEFAULT_GRADIENT_BOOSTING_PARAMS.copy()
    if estimator_params is not None:
        override = dict(estimator_params)
        if "criterion" in override:
            raise ValueError(
                "Không truyền criterion: tham số này deprecated và không có tác dụng "
                "trong scikit-learn 1.9+."
            )
        params.update(override)
    preprocessing = create_tree_preprocessing_pipeline()
    estimator = GradientBoostingRegressor(**params)
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("regressor", estimator),
        ]
    )


def fit_gradient_boosting(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    estimator_params: Mapping[str, Any] | None = None,
) -> Pipeline:
    """Fit a new pipeline only on the training arrays supplied by the caller."""
    validate_gradient_boosting_inputs(X_train, y_train)
    pipeline = build_gradient_boosting_pipeline(estimator_params=estimator_params)
    pipeline.fit(X_train, y_train)
    return pipeline


def predict_gradient_boosting_with_diagnostics(
    pipeline: Pipeline,
    X: pd.DataFrame,
) -> dict[str, Any]:
    """Predict without fitting, preserve input index, clip at zero, and summarize."""
    if not isinstance(pipeline, Pipeline):
        raise TypeError("pipeline phải là sklearn Pipeline.")
    validate_gradient_boosting_inputs(X)
    check_is_fitted(pipeline)

    try:
        raw_values = np.asarray(pipeline.predict(X), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("pipeline.predict(X) phải trả về giá trị số.") from exc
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
    return {
        "raw_prediction": raw,
        "clipped_prediction": clipped,
        "diagnostics": diagnostics,
    }


def evaluate_gradient_boosting(
    y_true: pd.Series,
    raw_prediction: pd.Series,
    clipped_prediction: pd.Series,
    *,
    split: EvaluationSplit,
) -> dict[str, Any]:
    """Calculate separate raw/clipped regression metrics on train or validation."""
    if split not in ("train", "validation"):
        raise ValueError("Chỉ cho phép metric trên train hoặc validation.")
    if not all(
        isinstance(values, pd.Series)
        for values in (y_true, raw_prediction, clipped_prediction)
    ):
        raise TypeError("y_true và hai prediction phải là pandas Series.")
    if not (
        y_true.index.equals(raw_prediction.index)
        and y_true.index.equals(clipped_prediction.index)
    ):
        raise ValueError("Index của y_true và các prediction phải khớp.")

    actual, raw_values = validate_regression_inputs(y_true, raw_prediction)
    clipped_actual, clipped_values = validate_regression_inputs(y_true, clipped_prediction)
    if (actual < 0.0).any():
        raise ValueError("Target y_true không được âm.")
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
        "clipping_policy_status": "shared project policy; academic review remains separate",
    }


def main(argv: list[str] | None = None) -> None:
    """Show safe module status or run the experiment only with an explicit flag."""
    parser = argparse.ArgumentParser(description="Gradient Boosting BikeSharingForecast")
    parser.add_argument(
        "--run-experiment",
        action="store_true",
        help="Fit once on train and evaluate train/validation; test stays unused.",
    )
    args = parser.parse_args(argv)
    if args.run_experiment:
        from src.gradient_boosting_reporting import run_gradient_boosting_experiment

        result = run_gradient_boosting_experiment()
        print("Gradient Boosting initial experiment completed; test was not evaluated.")
        print(f"Transformed features: {result['transformed_feature_count']}")
        print(f"Artifacts: {len(result['artifacts'])} under outputs/models/gradient_boosting/")
        print("Training report: outputs/models/gradient_boosting/gradient_boosting_training_report.json")
        return

    pipeline = build_gradient_boosting_pipeline()
    estimator = pipeline.named_steps["regressor"]
    print("Gradient Boosting module is available; no research data was loaded or fitted.")
    print(f"Initial estimator configuration: {estimator.get_params(deep=False)}")
    print(CRITERION_COMPATIBILITY_NOTE)
    print("Only synthetic tests are in scope; research metrics and test evaluation do not exist.")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
