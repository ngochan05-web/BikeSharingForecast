import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.cv_feature_engineering import CV_CATEGORICAL_FEATURES, CV_NUMERICAL_FEATURES
from src.cv_preprocessing_pipeline import (
    create_cv_linear_preprocessing_pipeline,
    create_cv_preprocessing_pipeline,
    create_cv_tree_preprocessing_pipeline,
)
from src.linear_regression_cv import _synthetic_fold_fixture


def test_factories_are_independent_cloneable_and_unfitted():
    first = create_cv_linear_preprocessing_pipeline()
    second = create_cv_linear_preprocessing_pipeline()
    tree = create_cv_tree_preprocessing_pipeline()
    assert first is not second
    assert first.named_steps["feature_engineering"] is not second.named_steps["feature_engineering"]
    cloned = clone(first)
    assert isinstance(cloned, type(first))
    assert cloned.named_steps["feature_engineering"] is not first.named_steps["feature_engineering"]
    assert cloned.named_steps["preprocessor"] is not first.named_steps["preprocessor"]
    cloned_encoder = cloned.named_steps["preprocessor"].transformers[0][1]
    original_encoder = first.named_steps["preprocessor"].transformers[0][1]
    assert cloned_encoder is not original_encoder
    assert cloned_encoder.get_params() == original_encoder.get_params()
    assert not hasattr(first.named_steps["feature_engineering"], "n_features_in_")
    assert not hasattr(first.named_steps["preprocessor"], "transformers_")
    assert tree is not first


def test_strategy_validation():
    with pytest.raises(ValueError):
        create_cv_preprocessing_pipeline("random_forest")


def test_linear_encoder_and_scaler_fit_only_on_synthetic_fold_train():
    X_train, _, X_validation, _ = _synthetic_fold_fixture(0.0, unseen_validation=True)
    X_train_original = X_train.copy(deep=True)
    X_val_original = X_validation.copy(deep=True)
    pipeline = create_cv_linear_preprocessing_pipeline()
    pipeline.fit(X_train)
    engineer = pipeline.named_steps["feature_engineering"]
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    engineered_train = engineer.transform(X_train)
    scaler: StandardScaler = preprocessor.named_transformers_["numerical"]
    numeric = engineered_train.loc[:, CV_NUMERICAL_FEATURES].to_numpy(dtype=float)
    np.testing.assert_allclose(scaler.mean_, numeric.mean(axis=0))
    np.testing.assert_allclose(scaler.var_, numeric.var(axis=0, ddof=0))

    encoder: OneHotEncoder = preprocessor.named_transformers_["categorical"]
    validation_engineered = engineer.transform(X_validation)
    learned = {name: set(values.tolist()) for name, values in zip(CV_CATEGORICAL_FEATURES, encoder.categories_, strict=True)}
    unseen = [name for name in CV_CATEGORICAL_FEATURES if any(v not in learned[name] for v in validation_engineered[name].astype(object))]
    assert {"season", "mnth", "hr", "weekday", "weathersit", "hour_workingday"}.issubset(unseen)
    state_before = {name: values.copy() for name, values in learned.items()}
    scaler_mean_before = scaler.mean_.copy()
    transformed = pipeline.transform(X_validation)
    assert transformed.shape[0] == len(X_validation)
    assert transformed.shape[1] == len(preprocessor.get_feature_names_out())
    assert np.isfinite(transformed.data if sp.issparse(transformed) else transformed).all()
    for name, categories in zip(CV_CATEGORICAL_FEATURES, encoder.categories_, strict=True):
        assert set(categories.tolist()) == state_before[name]
    np.testing.assert_array_equal(scaler.mean_, scaler_mean_before)
    pd.testing.assert_frame_equal(X_train, X_train_original)
    pd.testing.assert_frame_equal(X_validation, X_val_original)


def test_tree_preprocessing_passes_numeric_without_scaling():
    X_train, _, X_validation, _ = _synthetic_fold_fixture(0.4, unseen_validation=False)
    pipeline = create_cv_tree_preprocessing_pipeline()
    pipeline.fit(X_train)
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    numeric_transformer = next(t for name, t, _ in preprocessor.transformers if name == "numerical")
    assert numeric_transformer == "passthrough"
    assert isinstance(preprocessor.named_transformers_["categorical"], OneHotEncoder)
    engineered = pipeline.named_steps["feature_engineering"].transform(X_validation)
    matrix = pipeline.transform(X_validation)
    names = preprocessor.get_feature_names_out().tolist()
    assert matrix.shape[1] == len(names)
    for name in CV_NUMERICAL_FEATURES:
        transformed_name = f"numerical__{name}"
        column = names.index(transformed_name)
        values = matrix[:, column].toarray().ravel() if sp.issparse(matrix) else matrix[:, column]
        np.testing.assert_allclose(values, engineered[name].to_numpy(dtype=float))
    assert not any(isinstance(t, StandardScaler) for _, t, _ in preprocessor.transformers)


def test_unknown_categories_do_not_change_transformed_feature_width_or_state():
    X_train, _, X_validation, _ = _synthetic_fold_fixture(0.0, unseen_validation=True)
    pipeline = create_cv_linear_preprocessing_pipeline().fit(X_train)
    preprocessor = pipeline.named_steps["preprocessor"]
    before_names = preprocessor.get_feature_names_out().copy()
    before_categories = [x.copy() for x in preprocessor.named_transformers_["categorical"].categories_]
    before_scaler = preprocessor.named_transformers_["numerical"].mean_.copy()
    output = pipeline.transform(X_validation)
    assert output.shape[1] == len(before_names)
    np.testing.assert_array_equal(preprocessor.get_feature_names_out(), before_names)
    for expected, actual in zip(before_categories, preprocessor.named_transformers_["categorical"].categories_, strict=True):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(preprocessor.named_transformers_["numerical"].mean_, before_scaler)


def test_fold_pipelines_do_not_share_learned_encoder_or_scaler_state():
    X_a, _, X_val_a, _ = _synthetic_fold_fixture(0.0)
    X_b, _, X_val_b, _ = _synthetic_fold_fixture(1.5, unseen_validation=False)
    pipeline_a = create_cv_linear_preprocessing_pipeline().fit(X_a)
    pipeline_b = create_cv_linear_preprocessing_pipeline().fit(X_b)
    pre_a, pre_b = pipeline_a.named_steps["preprocessor"], pipeline_b.named_steps["preprocessor"]
    assert pre_a is not pre_b
    assert not np.shares_memory(pre_a.named_transformers_["numerical"].mean_, pre_b.named_transformers_["numerical"].mean_)
    assert not np.allclose(pre_a.named_transformers_["numerical"].mean_, pre_b.named_transformers_["numerical"].mean_)
    assert pre_a.named_transformers_["categorical"].categories_ is not pre_b.named_transformers_["categorical"].categories_
    assert pipeline_a.transform(X_val_a).shape[0] == len(X_val_a)
    assert pipeline_b.transform(X_val_b).shape[0] == len(X_val_b)

