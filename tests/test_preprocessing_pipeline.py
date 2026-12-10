"""Independent synthetic tests for Step 5, Part D pipelines."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.feature_engineering import ALL_FEATURE_COLUMNS, RAW_FEATURE_COLUMNS
from src.preprocessing import NUMERICAL_FEATURES
from src.preprocessing_pipeline import (
    BINARY,
    LINEAR_CATEGORICAL,
    NUMERICAL,
    BikeFeatureEngineer,
    _clone_checks,
    _matrix_details,
    _synthetic_fold_checks,
    _synthetic_raw,
    _unknown_category_checks,
    build_pipeline_configuration,
    compare_preprocessing_results,
    create_column_transformer,
    create_feature_engineering_transformer,
    create_linear_preprocessing_pipeline,
    create_preprocessing_pipeline,
    create_tree_preprocessing_pipeline,
    get_pipeline_feature_names,
    summarize_pipeline_output,
    validate_pipeline_output,
)


def test_factories_return_fresh_unfitted_pipelines():
    first = create_linear_preprocessing_pipeline()
    second = create_linear_preprocessing_pipeline()
    assert isinstance(first, Pipeline)
    assert first is not second
    assert first.named_steps["feature_engineering"] is not second.named_steps["feature_engineering"]
    assert not hasattr(first.named_steps["feature_engineering"], "n_features_in_")
    with pytest.raises(NotFittedError):
        first.transform(_synthetic_raw())


def test_strategy_validation_is_explicit():
    for factory in (create_preprocessing_pipeline, create_column_transformer):
        with pytest.raises(ValueError, match="strategy"):
            factory("unknown")


def test_feature_engineer_requires_fit_and_emits_twenty_columns():
    transformer = create_feature_engineering_transformer()
    raw = _synthetic_raw()
    with pytest.raises(NotFittedError):
        transformer.transform(raw)
    transformer.fit(raw)
    result = transformer.transform(raw)
    assert tuple(result.columns) == ALL_FEATURE_COLUMNS
    assert result.shape == (len(raw), 20)
    assert tuple(transformer.get_feature_names_out()) == ALL_FEATURE_COLUMNS


def test_feature_engineer_preserves_input_index_order_and_does_not_mutate():
    raw = _synthetic_raw()
    before = raw.copy(deep=True)
    result = BikeFeatureEngineer().fit(raw).transform(raw)
    pd.testing.assert_frame_equal(raw, before)
    assert result.index.equals(raw.index)
    assert result.index.tolist() == raw.index.tolist()


def test_fit_target_does_not_change_feature_engineering():
    raw = _synthetic_raw()
    y1 = pd.Series(np.arange(len(raw)), index=raw.index)
    y2 = pd.Series(np.arange(len(raw)) * -1000, index=raw.index)
    first = BikeFeatureEngineer().fit(raw, y1).transform(raw)
    second = BikeFeatureEngineer().fit(raw, y2).transform(raw)
    pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize("bad_kind", ["missing", "extra", "forbidden", "duplicate"])
def test_feature_engineer_rejects_schema_errors(bad_kind):
    raw = _synthetic_raw()
    if bad_kind == "missing":
        raw = raw.drop(columns=["temp"])
    elif bad_kind == "extra":
        raw["spare"] = 0
    elif bad_kind == "forbidden":
        raw["cnt"] = 1
    else:
        raw = raw.loc[:, list(RAW_FEATURE_COLUMNS)]
        raw.columns = [*RAW_FEATURE_COLUMNS[:-1], "temp"]
    with pytest.raises((ValueError, KeyError)):
        BikeFeatureEngineer().fit(raw)


@pytest.mark.parametrize(("column", "value"), [("hr", 24), ("mnth", 0), ("weekday", 7), ("workingday", 2), ("temp", np.inf), ("hum", np.nan)])
def test_feature_engineer_rejects_bad_domains_and_nonfinite_values(column, value):
    raw = _synthetic_raw()
    raw.loc[raw.index[0], column] = value
    with pytest.raises((ValueError, TypeError)):
        BikeFeatureEngineer().fit(raw)


def test_column_transformer_groups_are_complete_disjoint_and_ordered():
    ct = create_column_transformer("linear")
    assert isinstance(ct, ColumnTransformer)
    assert ct.remainder == "drop"
    assert [(name, len(columns)) for name, _, columns in ct.transformers] == [
        ("categorical", 7), ("numerical", 8), ("binary", 5)
    ]
    all_columns = [column for _, _, columns in ct.transformers for column in columns]
    assert len(all_columns) == 20
    assert len(all_columns) == len(set(all_columns))


def test_linear_and_tree_pipeline_transformers_have_expected_components():
    linear = create_linear_preprocessing_pipeline().named_steps["column_transformer"]
    tree = create_tree_preprocessing_pipeline().named_steps["column_transformer"]
    assert isinstance(linear.transformers[0][1], OneHotEncoder)
    assert linear.transformers[0][1].handle_unknown == "ignore"
    assert linear.transformers[0][1].drop is None
    assert linear.transformers[0][1].sparse_output is True
    assert isinstance(linear.transformers[1][1], StandardScaler)
    assert linear.transformers[1][1].with_mean is True
    assert linear.transformers[1][1].with_std is True
    assert tree.transformers[1][1] == "passthrough"
    assert linear.transformers[2][1] == tree.transformers[2][1] == "passthrough"


def test_pipeline_output_names_unique_and_schema_is_twenty_to_encoded():
    raw = _synthetic_raw(16)
    for pipeline in (create_linear_preprocessing_pipeline(), create_tree_preprocessing_pipeline()):
        pipeline.fit(raw)
        matrix = pipeline.transform(raw)
        names = get_pipeline_feature_names(pipeline)
        assert len(names) == matrix.shape[1]
        assert len(set(names)) == len(names)
        assert matrix.shape[0] == len(raw)
        assert matrix.shape[1] > len(ALL_FEATURE_COLUMNS)
        assert all(not name.endswith(("__cnt", "__casual", "__registered", "__instant", "__yr")) for name in names)
        check = validate_pipeline_output(pipeline, raw, matrix)
        assert check["engineered_feature_count"] == 20
        assert check["finite"]


def test_fit_transform_and_binary_passthrough_are_finite():
    raw = _synthetic_raw(16)
    for pipeline in (create_linear_preprocessing_pipeline(), create_tree_preprocessing_pipeline()):
        pipeline.fit(raw)
        matrix = pipeline.transform(raw)
        assert _matrix_details(matrix)["finite"]
        assert matrix.shape[0] == len(raw)
        assert sp.issparse(matrix)


def test_linear_scaler_fits_only_train_and_tree_numerical_is_passthrough():
    raw = _synthetic_raw(12)
    train, later = raw.iloc[:8], raw.iloc[8:].copy()
    later.loc[:, "temp"] = 50.0
    linear = create_linear_preprocessing_pipeline().fit(train)
    tree = create_tree_preprocessing_pipeline().fit(train)
    linear_scaler = linear.named_steps["column_transformer"].named_transformers_[NUMERICAL]
    tree_ct = tree.named_steps["column_transformer"]
    assert np.isclose(linear_scaler.mean_[NUMERICAL_FEATURES.index("temp")], train["temp"].mean())
    assert tree_ct.transformers[1][1] == "passthrough"
    state = linear_scaler.mean_.copy()
    linear.transform(later)
    np.testing.assert_array_equal(linear_scaler.mean_, state)


def test_transform_does_not_mutate_rows_or_pipeline_fitted_state():
    raw = _synthetic_raw(12)
    pipeline = create_linear_preprocessing_pipeline().fit(raw.iloc[:8])
    ct = pipeline.named_steps["column_transformer"]
    scaler = ct.named_transformers_[NUMERICAL]
    encoder = ct.named_transformers_[LINEAR_CATEGORICAL]
    mean_before = scaler.mean_.copy()
    categories_before = [item.copy() for item in encoder.categories_]
    query = raw.iloc[8:].copy(deep=True)
    original = query.copy(deep=True)
    output = pipeline.transform(query)
    pd.testing.assert_frame_equal(query, original)
    np.testing.assert_array_equal(mean_before, scaler.mean_)
    assert all(np.array_equal(a, b) for a, b in zip(categories_before, encoder.categories_, strict=True))
    assert output.shape[0] == len(query)


def test_valid_unseen_and_invalid_categories_are_distinguished():
    checks = _unknown_category_checks()
    assert set(checks) == {"linear", "tree"}
    assert all(all(values.values()) for values in checks.values())


def test_clone_has_no_fitted_state_and_fits_independently():
    checks = _clone_checks()
    assert all(all(values.values()) for values in checks.values())


def test_clone_set_params_updates_encoder_configuration():
    pipeline = clone(create_linear_preprocessing_pipeline())
    pipeline.set_params(column_transformer__categorical__handle_unknown="ignore")
    assert pipeline.named_steps["column_transformer"].transformers[0][1].handle_unknown == "ignore"
    assert not hasattr(pipeline.named_steps["feature_engineering"], "n_features_in_")


def test_synthetic_temporal_fold_fits_separate_scaler_on_each_fold_train():
    result = _synthetic_fold_checks()
    assert result["model_cross_validation_run"] is False
    assert len(result["folds"]) == 2
    assert all(fold["mean_matches_train"] and fold["finite_validation_transform"] for fold in result["folds"])


def test_matrix_memory_calculations_match_sparse_buffers_and_dense_estimate():
    matrix = sp.csr_matrix(np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float64))
    detail = _matrix_details(matrix)
    assert detail["actual_matrix_bytes"] == matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    assert detail["estimated_dense_bytes"] == 2 * 2 * np.dtype(np.float64).itemsize
    assert detail["density"] == pytest.approx(0.5)


def test_output_summary_contains_structure_only():
    raw = _synthetic_raw()
    pipeline = create_linear_preprocessing_pipeline().fit(raw)
    matrix = pipeline.transform(raw)
    summary = summarize_pipeline_output("linear", "train", matrix, len(raw))
    assert summary["input_features"] == 11
    assert summary["engineered_features"] == 20
    assert summary["output_rows"] == len(raw)
    assert summary["fit_scope"] == "train_only"
    assert "mean_cnt" not in summary


def test_part_c_equivalence_for_synthetic_splits():
    raw = _synthetic_raw(16)
    raw_splits = {"train": raw.iloc[:8].copy(), "validation": raw.iloc[8:12].copy(), "test": raw.iloc[12:].copy()}
    from src.feature_engineering import build_engineered_features
    engineered = {name: build_engineered_features(part) for name, part in raw_splits.items()}
    pipelines = {strategy: create_preprocessing_pipeline(strategy) for strategy in ("linear", "tree")}
    for pipeline in pipelines.values():
        pipeline.fit(raw_splits["train"])
    result = compare_preprocessing_results(pipelines, raw_splits, engineered)
    assert all(item["equivalent"] for splits in result["outputs"].values() for item in splits.values())


def test_pipeline_configuration_is_json_safe_and_does_not_serialize_estimators():
    configuration = build_pipeline_configuration()
    serialized = json.dumps(configuration, allow_nan=False)
    assert "BikeFeatureEngineer" in serialized
    assert "estimator" not in configuration
    assert configuration["fit_scope"] == "train_only"


def test_check_is_fitted_recognizes_fitted_transformer():
    transformer = BikeFeatureEngineer().fit(_synthetic_raw())
    check_is_fitted(transformer)

