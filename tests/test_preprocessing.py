from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import matplotlib.pyplot as plt
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from src.feature_engineering import build_engineered_features
from src.preprocessing import (
    build_encoding_summary,
    build_scaling_summary,
    build_strategy_matrices,
    build_transformed_feature_names,
    create_categorical_encoder,
    create_numerical_scaler,
    fit_categorical_encoder,
    fit_numerical_scaler,
    plot_encoded_feature_counts,
    plot_scaling_before_after,
    prepare_preprocessing,
    resolve_feature_groups,
    transform_categorical_features,
    transform_numerical_features,
    validate_preprocessing_input,
)


def _raw_features(seasons: tuple[int, ...] = (1, 2, 3, 4), n: int | None = None) -> pd.DataFrame:
    length = n or len(seasons)
    values = {
        "season": list(seasons)[:length],
        "mnth": [(index % 12) + 1 for index in range(length)],
        "hr": [(index * 5) % 24 for index in range(length)],
        "holiday": [index % 2 for index in range(length)],
        "weekday": [index % 7 for index in range(length)],
        "workingday": [(index // 2) % 2 for index in range(length)],
        "weathersit": [(index % 4) + 1 for index in range(length)],
        "temp": np.linspace(0.1, 0.8, length),
        "atemp": np.linspace(0.15, 0.85, length),
        "hum": np.linspace(0.2, 0.9, length),
        "windspeed": np.linspace(0.0, 0.7, length),
    }
    return pd.DataFrame(values, index=pd.Index([10 + 3 * i for i in range(length)], name="row_id"))


def _engineered(seasons: tuple[int, ...] = (1, 2, 3, 4), n: int | None = None) -> pd.DataFrame:
    raw = _raw_features(seasons, n)
    dates = pd.Series(pd.date_range("2011-01-02", periods=len(raw), freq="D"), index=raw.index)
    metadata = pd.DataFrame(
        {"dteday": dates, "timestamp": dates + pd.to_timedelta(raw["hr"], unit="h")},
        index=raw.index,
    )
    # Correct the weekday field to match the independently generated metadata.
    raw["weekday"] = ((dates.dt.day_of_week + 1) % 7).astype("int64")
    return build_engineered_features(raw, metadata)


def _fitted(train: pd.DataFrame | None = None):
    groups = resolve_feature_groups()
    training = train if train is not None else _engineered()
    encoder = fit_categorical_encoder(create_categorical_encoder(), training, groups)
    scaler = fit_numerical_scaler(create_numerical_scaler(), training, groups)
    return groups, encoder, scaler, training


def test_feature_groups_are_complete_disjoint_and_match_schema():
    groups = resolve_feature_groups()
    flattened = [column for values in groups.values() for column in values]
    assert tuple(groups["categorical"]) == (
        "season", "mnth", "hr", "weekday", "weathersit", "day_period", "hour_workingday"
    )
    assert len(groups["categorical"]) == 7
    assert len(groups["binary"]) == 5
    assert len(groups["numerical"]) == 8
    assert len(flattened) == len(set(flattened)) == 20


def test_input_validation_accepts_engineered_schema_and_preserves_input():
    frame = _engineered()
    before = frame.copy(deep=True)
    validate_preprocessing_input(frame, resolve_feature_groups())
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("bad_column", ["cnt", "casual", "registered", "instant", "yr", "dteday", "timestamp"])
def test_input_rejects_forbidden_or_extra_columns(bad_column):
    frame = _engineered()
    frame[bad_column] = 0
    with pytest.raises(ValueError, match="20 đặc trưng"):
        validate_preprocessing_input(frame)


def test_input_rejects_missing_column():
    with pytest.raises(ValueError, match="20 đặc trưng"):
        validate_preprocessing_input(_engineered().drop(columns="temp"))


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_input_rejects_nonfinite_numerical_values(bad_value):
    frame = _engineered()
    frame.loc[frame.index[0], "temp"] = bad_value
    with pytest.raises(ValueError, match="NaN hoặc Infinity|giá trị thiếu"):
        validate_preprocessing_input(frame)


@pytest.mark.parametrize("column,bad_value", [("workingday", 2), ("holiday", -1), ("is_weekend", 0.5)])
def test_input_rejects_invalid_binary_values(column, bad_value):
    frame = _engineered()
    frame[column] = frame[column].astype(float)
    frame.loc[frame.index[0], column] = bad_value
    with pytest.raises(ValueError, match="binary|0 hoặc 1"):
        validate_preprocessing_input(frame)


@pytest.mark.parametrize("column,bad_value", [("season", 5), ("weathersit", 0), ("day_period", "dawn")])
def test_input_rejects_invalid_categorical_domain(column, bad_value):
    frame = _engineered()
    frame[column] = frame[column].astype(object)
    frame.loc[frame.index[0], column] = bad_value
    with pytest.raises(ValueError, match="category sai miền"):
        validate_preprocessing_input(frame)


def test_encoder_and_scaler_factories_return_fresh_unfitted_estimators():
    first_encoder, second_encoder = create_categorical_encoder(), create_categorical_encoder()
    first_scaler, second_scaler = create_numerical_scaler(), create_numerical_scaler()
    assert first_encoder is not second_encoder
    assert first_scaler is not second_scaler
    assert first_encoder.handle_unknown == "ignore"
    assert first_encoder.drop is None
    assert first_encoder.sparse_output is True
    assert np.dtype(first_encoder.dtype) == np.dtype(np.float64)
    assert first_scaler.with_mean and first_scaler.with_std
    with pytest.raises(NotFittedError):
        check_is_fitted(first_encoder)
    with pytest.raises(NotFittedError):
        check_is_fitted(first_scaler)


def test_encoder_categories_are_learned_from_train_only_and_names_from_sklearn():
    train = _engineered((1, 2, 3))
    groups, encoder, _, train = _fitted(train)
    assert encoder.categories_[0].tolist() == [1, 2, 3]
    summary = build_encoding_summary(encoder, train, groups)
    assert summary.loc[summary.feature_name == "season", "encoded_column_count"].item() == 3
    names = build_transformed_feature_names(encoder, groups)
    assert names.output_feature_name.tolist()[:3] == encoder.get_feature_names_out(groups["categorical"]).tolist()[:3]
    assert names.output_feature_name.is_unique


def test_valid_unseen_category_is_all_zero_for_its_group_and_other_groups_encode():
    train = _engineered((1, 2, 3))
    groups, encoder, _, _ = _fitted(train)
    unseen = _engineered((4,))
    encoded = transform_categorical_features(encoder, unseen, groups)
    names = encoder.get_feature_names_out(groups["categorical"]).tolist()
    season_indices = [i for i, name in enumerate(names) if name.startswith("season_")]
    month_indices = [i for i, name in enumerate(names) if name.startswith("mnth_")]
    assert encoded[0, season_indices].sum() == 0
    assert encoded[0, month_indices].sum() == 1


def test_scaler_fit_parameters_are_train_statistics_and_ddof_zero():
    groups, _, scaler, train = _fitted()
    summary = build_scaling_summary(scaler, train, groups)
    for i, column in enumerate(groups["numerical"]):
        values = train[column].to_numpy(dtype=float)
        assert scaler.mean_[i] == pytest.approx(values.mean())
        assert scaler.var_[i] == pytest.approx(values.var(ddof=0))
        assert scaler.scale_[i] == pytest.approx(np.sqrt(values.var(ddof=0)) if values.var(ddof=0) else 1)
        assert summary.loc[summary.feature_name == column, "train_mean_after"].item() == pytest.approx(0, abs=1e-12)
        assert summary.loc[summary.feature_name == column, "train_std_after"].item() == pytest.approx(1, abs=1e-12)


def test_scaler_handles_constant_column_using_scale_one():
    train = _engineered()
    train["temp"] = 0.25
    groups, _, scaler, train = _fitted(train)
    summary = build_scaling_summary(scaler, train, groups)
    row = summary.loc[summary.feature_name == "temp"].iloc[0]
    assert row.constant_feature
    assert row.scaler_variance == 0
    assert row.scaler_scale == 1
    assert row.train_std_after == 0


def test_transform_preserves_index_and_does_not_change_estimator_state():
    groups, encoder, scaler, train = _fitted()
    frame = _engineered((4, 3, 2, 1))
    before_mean = scaler.mean_.copy()
    before_categories = [item.copy() for item in encoder.categories_]
    transformed = transform_numerical_features(scaler, frame, groups)
    encoded = transform_categorical_features(encoder, frame, groups)
    assert transformed.index.equals(frame.index)
    assert tuple(transformed.columns) == tuple(groups["numerical"])
    assert encoded.shape[0] == len(frame)
    np.testing.assert_array_equal(scaler.mean_, before_mean)
    for actual, expected in zip(encoder.categories_, before_categories, strict=True):
        np.testing.assert_array_equal(actual, expected)
    pd.testing.assert_frame_equal(train, _engineered())


def test_transformed_train_std_and_binary_values_are_preserved():
    groups, encoder, scaler, train = _fitted()
    transformed = transform_numerical_features(scaler, train, groups)
    assert np.allclose(transformed.std(ddof=0), 1.0)
    assert train[list(groups["binary"])].isin([0, 1]).all().all()
    pd.testing.assert_frame_equal(train[list(groups["binary"])], _engineered()[list(groups["binary"])])


def test_strategy_matrices_have_consistent_shapes_and_tree_numeric_passthrough():
    groups, encoder, scaler, train = _fitted()
    splits = {name: train.copy(deep=True) for name in ("train", "validation", "test")}
    matrices, checks = build_strategy_matrices(encoder, scaler, splits, groups)
    encoded_count = len(encoder.get_feature_names_out(groups["categorical"]))
    assert matrices["linear"]["train"].shape == (len(train), encoded_count + 8 + 5)
    assert matrices["tree"]["validation"].shape == matrices["linear"]["validation"].shape
    assert all(sp.isspmatrix_csr(matrix) for path in matrices.values() for matrix in path.values())
    assert all(all(values.values()) for values in checks["binary_preservation_checks"].values())
    linear_numeric = matrices["linear"]["train"][:, -13:-5].toarray()
    tree_numeric = matrices["tree"]["train"][:, -13:-5].toarray()
    assert not np.allclose(linear_numeric, train[list(groups["numerical"])].to_numpy())
    np.testing.assert_allclose(tree_numeric, train[list(groups["numerical"])].to_numpy())


def test_encoding_and_scaling_summaries_match_fitted_components():
    groups, encoder, scaler, train = _fitted()
    encoding = build_encoding_summary(encoder, train, groups)
    scaling = build_scaling_summary(scaler, train, groups)
    assert len(encoding) == 7
    assert encoding.encoded_column_count.sum() == len(encoder.get_feature_names_out(groups["categorical"]))
    assert (encoding.fit_scope == "train_only").all()
    assert len(scaling) == 8
    assert (scaling.fit_scope == "train_only").all()
    assert scaling.finite_check.all()


def test_prepare_preprocessing_does_not_mutate_features_and_has_unique_output_names():
    train = _engineered()
    before = train.copy(deep=True)
    prepared = prepare_preprocessing(
        {name: train.copy(deep=True) for name in ("train", "validation", "test")}
    )
    assert len(prepared["feature_names"]) == prepared["report"]["actual_output_feature_count"]
    assert prepared["feature_names"].output_feature_name.is_unique
    assert prepared["report"]["leakage_checks"]["validation_test_targets_not_inspected"]
    pd.testing.assert_frame_equal(train, before)


def test_export_outputs_json_strict_and_tables_written_in_test_directory(tmp_path):
    prepared = prepare_preprocessing(
        {name: _engineered() for name in ("train", "validation", "test")}
    )
    report = prepared["report"]
    encoded = prepared["encoding_summary"]
    scaled = prepared["scaling_summary"]
    names = prepared["feature_names"]
    # A small local export check keeps unit-test files separate from research outputs.
    json_text = json.dumps(report, allow_nan=False)
    reread = json.loads(json_text, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    assert reread["status"]["academic_review_complete"] is False
    encoded.to_csv(tmp_path / "encoding_summary.csv", index=False)
    scaled.to_csv(tmp_path / "scaling_summary.csv", index=False)
    names.to_csv(tmp_path / "transformed_feature_names.csv", index=False)
    assert pd.read_csv(tmp_path / "encoding_summary.csv").shape[0] == 7
    assert pd.read_csv(tmp_path / "scaling_summary.csv").shape[0] == 8
    assert pd.read_csv(tmp_path / "transformed_feature_names.csv").shape[0] == report["actual_output_feature_count"]


def test_new_figures_save_png_with_titles_and_axis_labels(tmp_path):
    groups, encoder, scaler, train = _fitted()
    encoding = build_encoding_summary(encoder, train, groups)
    scaling_path = tmp_path / "scaling.png"
    counts_path = tmp_path / "counts.png"
    scaling_fig = plot_scaling_before_after(train, scaler, scaling_path, groups)
    counts_fig = plot_encoded_feature_counts(encoding, counts_path)
    try:
        assert scaling_path.is_file() and scaling_path.stat().st_size > 0
        assert counts_path.is_file() and counts_path.stat().st_size > 0
        assert len(scaling_fig.axes) == 2
        assert scaling_fig.axes[0].get_title() == "Trước StandardScaler"
        assert scaling_fig.axes[0].get_ylabel() == "Giá trị gốc"
        assert counts_fig.axes[0].get_xlabel() == "Biến categorical"
        assert counts_fig.axes[0].get_ylabel() == "Số cột được tạo"
    finally:
        plt.close(scaling_fig)
        plt.close(counts_fig)
