"""Leakage-aware, cloneable feature engineering for temporal CV (18 features)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.data_splitting import FEATURE_ORDER as RAW_INPUT_FEATURES
from src.feature_engineering import (
    add_day_period_feature,
    add_hour_cyclical_features,
    add_hour_workingday_interaction,
    add_month_cyclical_features,
    add_weekend_feature,
    validate_feature_input,
)
from src.temporal_cv_confirmation import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    DERIVED_FEATURES,
    EXCLUDED_FEATURES,
    NUMERICAL_FEATURES,
    RAW_FEATURES,
)

CV_RAW_FEATURES = tuple(RAW_FEATURES)
CV_DERIVED_FEATURES = tuple(DERIVED_FEATURES)
CV_CANDIDATE_FEATURES = (*CV_RAW_FEATURES, *CV_DERIVED_FEATURES)
CV_CATEGORICAL_FEATURES = tuple(CATEGORICAL_FEATURES)
CV_BINARY_FEATURES = tuple(BINARY_FEATURES)
CV_NUMERICAL_FEATURES = tuple(NUMERICAL_FEATURES)
CV_EXCLUDED_FEATURES = tuple(EXCLUDED_FEATURES)


def validate_cv_raw_features(X: pd.DataFrame) -> None:
    """Validate the strict 11-column raw schema without changing the input."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X phải là pandas DataFrame.")
    if tuple(X.columns) != tuple(RAW_INPUT_FEATURES):
        forbidden = {"cnt", "casual", "registered", "instant", "timestamp", "dteday", "yr"}
        found = sorted(forbidden.intersection(map(str, X.columns)))
        if found:
            raise ValueError(f"X chứa target/leakage/metadata không được phép: {found}.")
        raise ValueError(
            "X phải có đúng 11 raw features theo thứ tự xác nhận; "
            f"thực tế={tuple(X.columns)}."
        )
    validate_feature_input(X)


class CVFeatureEngineer(TransformerMixin, BaseEstimator):
    """Create the confirmed 18 CV candidates using calendar-only rules.

    No target statistics or target-derived peak flags are computed.  Existing
    deterministic feature helpers are applied independently to the raw frame,
    then only the confirmed seven derived columns are assembled.
    """

    def __init__(self) -> None:
        pass

    def fit(self, X: pd.DataFrame, y: Any = None) -> CVFeatureEngineer:
        validate_cv_raw_features(X)
        self.n_features_in_ = len(CV_RAW_FEATURES)
        self.feature_names_in_ = np.asarray(CV_RAW_FEATURES, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, attributes=["n_features_in_", "feature_names_in_"])
        validate_cv_raw_features(X)
        if tuple(X.columns) != tuple(self.feature_names_in_):
            raise ValueError("Raw input schema khác schema khi fit CVFeatureEngineer.")

        result = X.copy(deep=True)
        derivations = (
            (add_hour_cyclical_features, ("hour_sin", "hour_cos")),
            (add_month_cyclical_features, ("month_sin", "month_cos")),
            (add_weekend_feature, ("is_weekend",)),
            (add_day_period_feature, ("day_period",)),
            (add_hour_workingday_interaction, ("hour_workingday",)),
        )
        for function, columns in derivations:
            derived = function(X)
            for column in columns:
                result[column] = derived[column].copy()

        result = result.loc[:, CV_CANDIDATE_FEATURES]
        if tuple(result.columns) != CV_CANDIDATE_FEATURES:
            raise RuntimeError("CV Feature Engineering tạo sai schema 18 cột.")
        if result.isna().to_numpy().any():
            raise ValueError("CV Feature Engineering tạo giá trị thiếu.")
        numeric = result.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        if not np.isfinite(numeric).all():
            raise ValueError("CV Feature Engineering tạo NaN hoặc Infinity.")
        if len(result) != len(X) or not result.index.equals(X.index):
            raise RuntimeError("CV Feature Engineering làm đổi số dòng hoặc index.")
        if set(CV_EXCLUDED_FEATURES).intersection(result.columns):
            raise RuntimeError("Peak flags không được xuất hiện trong CV output.")
        return result

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        check_is_fitted(self, attributes=["n_features_in_"])
        if input_features is not None and tuple(input_features) != CV_RAW_FEATURES:
            raise ValueError("input_features không khớp raw schema của CV.")
        return np.asarray(CV_CANDIDATE_FEATURES, dtype=object)


def create_cv_feature_engineering_transformer() -> CVFeatureEngineer:
    """Return a new, unfitted, sklearn-cloneable CV feature transformer."""
    return CVFeatureEngineer()
