"""Fold-local preprocessing factories for the confirmed 18-feature CV schema."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.cv_feature_engineering import (
    CV_BINARY_FEATURES,
    CV_CATEGORICAL_FEATURES,
    CV_NUMERICAL_FEATURES,
    create_cv_feature_engineering_transformer,
)

STRATEGIES = ("linear", "tree")
SPARSE_THRESHOLD = 1.0


def create_cv_preprocessing_pipeline(strategy: str) -> Pipeline:
    """Create a fresh, unfitted 18-feature preprocessing Pipeline.

    OneHotEncoder learns categories only in ``fit`` for the caller's fold
    training data.  Linear strategy scales numerical values; tree strategy
    passes them through. Binary values are passed through in both cases.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy phải là một trong {STRATEGIES}; nhận {strategy!r}.")

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        drop=None,
        dtype=float,
        sparse_output=True,
    )
    numerical_transformer = StandardScaler(with_mean=True, with_std=True) if strategy == "linear" else "passthrough"
    columns = ColumnTransformer(
        transformers=[
            ("categorical", encoder, list(CV_CATEGORICAL_FEATURES)),
            ("numerical", numerical_transformer, list(CV_NUMERICAL_FEATURES)),
            ("binary", "passthrough", list(CV_BINARY_FEATURES)),
        ],
        remainder="drop",
        sparse_threshold=SPARSE_THRESHOLD,
        verbose_feature_names_out=True,
    )
    return Pipeline(
        steps=[
            ("feature_engineering", create_cv_feature_engineering_transformer()),
            ("preprocessor", columns),
        ]
    )


def create_cv_linear_preprocessing_pipeline() -> Pipeline:
    """Fresh CV pipeline: feature engineering, fold-local OHE and scaling."""
    return create_cv_preprocessing_pipeline("linear")


def create_cv_tree_preprocessing_pipeline() -> Pipeline:
    """Fresh CV pipeline: feature engineering, fold-local OHE, no scaling."""
    return create_cv_preprocessing_pipeline("tree")
