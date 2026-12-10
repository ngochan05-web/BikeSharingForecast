import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.cv_feature_engineering import (
    CV_BINARY_FEATURES,
    CV_CANDIDATE_FEATURES,
    CV_CATEGORICAL_FEATURES,
    CV_DERIVED_FEATURES,
    CV_EXCLUDED_FEATURES,
    CV_NUMERICAL_FEATURES,
    CV_RAW_FEATURES,
    CVFeatureEngineer,
    create_cv_feature_engineering_transformer,
)


def raw_fixture() -> pd.DataFrame:
    hours = np.array([0, 5, 6, 11, 12, 17, 18, 23])
    return pd.DataFrame(
        {
            "season": [1, 1, 2, 2, 3, 3, 4, 4],
            "mnth": [1, 2, 3, 4, 5, 6, 11, 12],
            "hr": hours,
            "holiday": [0, 0, 0, 0, 0, 0, 1, 0],
            "weekday": [1, 2, 3, 4, 5, 0, 6, 1],
            "workingday": [1, 1, 1, 1, 1, 0, 0, 1],
            "weathersit": [1, 2, 1, 2, 1, 2, 3, 4],
            "temp": np.linspace(0.1, 0.8, len(hours)),
            "atemp": np.linspace(0.12, 0.82, len(hours)),
            "hum": np.linspace(0.25, 0.95, len(hours)),
            "windspeed": np.linspace(0.01, 0.08, len(hours)),
        },
        index=pd.Index([11, 13, 18, 22, 31, 44, 52, 70], name="source_row"),
    )


def test_confirmed_18_feature_groups_are_exact_disjoint_partition():
    assert len(CV_RAW_FEATURES) == 11
    assert len(CV_DERIVED_FEATURES) == 7
    assert len(CV_CANDIDATE_FEATURES) == 18
    assert len(CV_CATEGORICAL_FEATURES) == 7
    assert len(CV_BINARY_FEATURES) == 3
    assert len(CV_NUMERICAL_FEATURES) == 8
    groups = CV_CATEGORICAL_FEATURES + CV_BINARY_FEATURES + CV_NUMERICAL_FEATURES
    assert len(set(groups)) == 18
    assert set(groups) == set(CV_CANDIDATE_FEATURES)
    assert set(CV_EXCLUDED_FEATURES) == {"is_rush_hour", "is_nonworking_peak"}


def test_factory_is_cloneable_fresh_and_unfitted():
    first = create_cv_feature_engineering_transformer()
    second = create_cv_feature_engineering_transformer()
    assert isinstance(first, CVFeatureEngineer)
    assert first is not second
    assert clone(first).get_params() == first.get_params()
    assert not hasattr(first, "n_features_in_")


def test_engineer_outputs_exact_schema_formulas_index_and_no_mutation():
    X = raw_fixture()
    original = X.copy(deep=True)
    transformer = create_cv_feature_engineering_transformer().fit(X)
    result = transformer.transform(X)

    assert tuple(result.columns) == CV_CANDIDATE_FEATURES
    assert len(result) == len(X)
    assert result.index.equals(X.index)
    pd.testing.assert_frame_equal(X, original)
    assert not set(CV_EXCLUDED_FEATURES).intersection(result.columns)
    assert result[["holiday", "workingday", "is_weekend"]].isin([0, 1]).all().all()
    np.testing.assert_allclose(result.hour_sin, np.sin(2 * np.pi * X.hr / 24))
    np.testing.assert_allclose(result.hour_cos, np.cos(2 * np.pi * X.hr / 24))
    np.testing.assert_allclose(result.month_sin, np.sin(2 * np.pi * (X.mnth - 1) / 12))
    np.testing.assert_allclose(result.month_cos, np.cos(2 * np.pi * (X.mnth - 1) / 12))
    assert result.is_weekend.tolist() == [0, 0, 0, 0, 0, 1, 1, 0]
    assert result.day_period.astype(object).tolist() == ["night", "night", "morning", "morning", "afternoon", "afternoon", "evening", "evening"]
    assert result.hour_workingday.astype(object).tolist() == ["h00_w1", "h05_w1", "h06_w1", "h11_w1", "h12_w1", "h17_w0", "h18_w0", "h23_w1"]
    assert tuple(transformer.get_feature_names_out()) == CV_CANDIDATE_FEATURES


def test_transformer_does_not_use_or_learn_from_target():
    X = raw_fixture()
    target_a = pd.Series(np.arange(len(X)), index=X.index, name="cnt")
    target_b = pd.Series(np.arange(len(X)) * 1000.0, index=X.index, name="cnt")
    first = create_cv_feature_engineering_transformer().fit(X, target_a)
    second = create_cv_feature_engineering_transformer().fit(X, target_b)
    pd.testing.assert_frame_equal(first.transform(X), second.transform(X))


def test_engineering_rejects_peak_leakage_and_target_or_metadata_columns():
    X = raw_fixture()
    for forbidden in ("cnt", "casual", "registered", "instant", "yr", "dteday", "timestamp", "is_rush_hour", "is_nonworking_peak"):
        invalid = X.assign(**{forbidden: 1})
        with pytest.raises(ValueError):
            create_cv_feature_engineering_transformer().fit(invalid)


@pytest.mark.parametrize(
    ("column", "value"),
    [("hr", 24), ("mnth", 13), ("weekday", 7), ("holiday", 2), ("workingday", -1), ("season", 0), ("weathersit", 5)],
)
def test_engineering_rejects_invalid_calendar_domains(column, value):
    X = raw_fixture()
    X.iloc[0, X.columns.get_loc(column)] = value
    with pytest.raises(ValueError):
        create_cv_feature_engineering_transformer().fit(X)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_engineering_rejects_missing_and_nonfinite_values(bad_value):
    X = raw_fixture()
    X.loc[X.index[0], "temp"] = bad_value
    with pytest.raises(ValueError):
        create_cv_feature_engineering_transformer().fit(X)


def test_transform_requires_fit_and_exact_input_order():
    X = raw_fixture()
    transformer = create_cv_feature_engineering_transformer()
    with pytest.raises((ValueError, AttributeError)):
        transformer.transform(X)
    transformer.fit(X)
    with pytest.raises(ValueError):
        transformer.transform(X.loc[:, list(reversed(X.columns))])

