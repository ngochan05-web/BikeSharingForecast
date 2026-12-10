"""Unit test cho Feature Engineering trên dữ liệu synthetic nhỏ."""

import json

import numpy as np
import pandas as pd
import pytest

from src.data_splitting import FEATURE_ORDER as RAW_ORDER
from src.feature_engineering import (
    ALL_FEATURE_COLUMNS,
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    DAY_PERIOD_LABELS,
    ENGINEERED_FEATURES,
    FEATURE_ORDER,
    NUMERICAL_FEATURES,
    add_day_period_feature,
    add_hour_cyclical_features,
    add_hour_workingday_interaction,
    add_month_cyclical_features,
    add_nonworking_peak_feature,
    add_rush_hour_feature,
    add_weekend_feature,
    build_engineered_features,
    build_engineered_schema,
    build_feature_engineering_report,
    build_feature_engineering_summary,
    export_feature_engineering_outputs,
    plot_cyclical_encoding,
    plot_peak_hour_features,
    summarize_peak_windows,
    validate_calendar_consistency,
    validate_engineered_features,
    validate_feature_input,
)


def _features(rows: int = 72) -> pd.DataFrame:
    timestamps = pd.date_range("2011-01-01 00:00:00", periods=rows, freq="h")
    weekday = (timestamps.day_of_week + 1) % 7
    workingday = np.where((weekday >= 1) & (weekday <= 5), 1, 0)
    frame = pd.DataFrame({
        "season": np.ones(rows, dtype="int64"),
        "mnth": timestamps.month.astype("int64"),
        "hr": timestamps.hour.astype("int64"),
        "holiday": np.zeros(rows, dtype="int64"),
        "weekday": weekday.astype("int64"),
        "workingday": workingday.astype("int64"),
        "weathersit": np.ones(rows, dtype="int64"),
        "temp": np.linspace(0.1, 0.9, rows),
        "atemp": np.linspace(0.2, 0.8, rows),
        "hum": np.full(rows, 0.5),
        "windspeed": np.full(rows, 0.25),
    }, index=pd.Index(np.arange(100, 100 + rows), name="row_id"))
    return frame.loc[:, RAW_ORDER]


def _metadata(features: pd.DataFrame, start="2011-01-01 00:00:00") -> pd.DataFrame:
    timestamps = pd.date_range(start, periods=len(features), freq="h")
    return pd.DataFrame({"dteday": timestamps.normalize(), "timestamp": timestamps}, index=features.index)


def _with_engineered_weekday_case() -> pd.DataFrame:
    result = _features(72)
    # Introduce a weekday holiday: not a weekend, although workingday=0.
    row = result.index[48]
    result.loc[row, "weekday"] = 1
    result.loc[row, "workingday"] = 0
    result.loc[row, "holiday"] = 1
    return result


def test_input_requires_exact_allowlist_and_numeric_finite_values():
    frame = _features()
    validate_feature_input(frame)
    with pytest.raises(ValueError, match="đúng 11"):
        validate_feature_input(frame.assign(cnt=1))
    broken = frame.copy()
    broken.loc[broken.index[0], "temp"] = np.inf
    with pytest.raises(ValueError, match="Infinity"):
        validate_feature_input(broken)
    missing = frame.copy()
    missing.loc[missing.index[0], "hum"] = np.nan
    with pytest.raises(ValueError, match="thiếu"):
        validate_feature_input(missing)


@pytest.mark.parametrize(
    ("column", "value"),
    [("hr", 24), ("hr", 1.5), ("mnth", 0), ("mnth", 13),
     ("weekday", 7), ("workingday", 2), ("holiday", -1),
     ("season", 5), ("weathersit", 0)],
)
def test_calendar_and_binary_domains_reject_invalid_values(column, value):
    frame = _features()
    if isinstance(value, float):
        frame[column] = frame[column].astype(float)
    frame.loc[frame.index[0], column] = value
    with pytest.raises(ValueError):
        validate_feature_input(frame)


def test_hour_cycle_uses_formula_domain_and_unit_circle():
    frame = _features(24)
    result = add_hour_cyclical_features(frame)
    angle = 2 * np.pi * frame.hr.to_numpy() / 24
    assert np.allclose(result.hour_sin, np.sin(angle))
    assert np.allclose(result.hour_cos, np.cos(angle))
    assert np.allclose(result.hour_sin**2 + result.hour_cos**2, 1.0, atol=1e-12)
    assert result.hr.equals(frame.hr)
    assert result.hour_sin.between(-1, 1).all() and result.hour_cos.between(-1, 1).all()


def test_month_cycle_uses_zero_based_month_angle_and_wraps():
    frame = _features(72)
    result = add_month_cyclical_features(frame)
    angle = 2 * np.pi * (frame.mnth.to_numpy() - 1) / 12
    assert np.allclose(result.month_sin, np.sin(angle))
    assert np.allclose(result.month_cos, np.cos(angle))
    assert np.allclose(result.month_sin**2 + result.month_cos**2, 1.0, atol=1e-12)
    jan = np.array([np.sin(0), np.cos(0)])
    month13 = np.array([np.sin(2 * np.pi * 12 / 12), np.cos(2 * np.pi * 12 / 12)])
    assert np.allclose(jan, month13, atol=1e-12)


def test_hour_23_and_zero_are_adjacent_on_cycle():
    angle_23, angle_0 = 2 * np.pi * 23 / 24, 0.0
    xy_23 = np.array([np.sin(angle_23), np.cos(angle_23)])
    xy_0 = np.array([np.sin(angle_0), np.cos(angle_0)])
    assert np.linalg.norm(xy_23 - xy_0) < np.linalg.norm(np.array([0.0, 1.0]) - np.array([0.0, -1.0]))


def test_weekend_uses_only_sunday_and_saturday_codes():
    frame = _features()
    result = add_weekend_feature(frame)
    assert set(result.is_weekend.unique()) <= {0, 1}
    assert result.loc[frame.weekday.isin([0, 6]), "is_weekend"].eq(1).all()
    assert result.loc[~frame.weekday.isin([0, 6]), "is_weekend"].eq(0).all()


def test_weekday_holiday_is_not_misclassified_as_weekend():
    frame = _with_engineered_weekday_case()
    result = add_weekend_feature(frame)
    row = frame.index[48]
    assert frame.loc[row, ["weekday", "workingday", "holiday"]].tolist() == [1, 0, 1]
    assert result.loc[row, "is_weekend"] == 0


@pytest.mark.parametrize("hour", [7, 8, 9, 16, 17, 18, 19])
def test_rush_hour_inclusive_endpoints_on_workdays(hour):
    frame = _features(72)
    frame["workingday"] = 1
    frame["hr"] = hour
    assert add_rush_hour_feature(frame).is_rush_hour.eq(1).all()


def test_rush_hour_excludes_workday_nonwindow_and_nonworkingday():
    frame = _features(3)
    frame["hr"] = [6, 15, 20]
    frame["workingday"] = 1
    assert add_rush_hour_feature(frame).is_rush_hour.eq(0).all()
    frame["hr"] = 8
    frame["workingday"] = 0
    assert add_rush_hour_feature(frame).is_rush_hour.eq(0).all()


@pytest.mark.parametrize("hour", [12, 13, 14, 15, 16])
def test_nonworking_peak_inclusive_endpoints(hour):
    frame = _features(2)
    frame["workingday"] = 0
    frame["hr"] = hour
    assert add_nonworking_peak_feature(frame).is_nonworking_peak.eq(1).all()


def test_peak_flags_are_mutually_exclusive():
    result = build_engineered_features(_features(), _metadata(_features()))
    assert not (result.is_rush_hour.astype(bool) & result.is_nonworking_peak.astype(bool)).any()


def test_day_period_covers_all_24_hours_without_overlap():
    frame = _features(24)
    result = add_day_period_feature(frame)
    assert result.day_period.astype(object).tolist() == [
        "night" if hour <= 5 else "morning" if hour <= 11 else "afternoon" if hour <= 17 else "evening"
        for hour in range(24)
    ]
    assert tuple(result.day_period.cat.categories) == DAY_PERIOD_LABELS
    assert result.day_period.nunique() == 4


def test_hour_workingday_has_distinct_fixed_width_labels_and_48_categories():
    frame = _features(48)
    frame["hr"] = np.repeat(np.arange(24), 2)
    frame["workingday"] = np.tile([0, 1], 24)
    result = add_hour_workingday_interaction(frame)
    assert result.hour_workingday.nunique() == 48
    assert len(result.hour_workingday.cat.categories) == 48
    assert result.hour_workingday.iloc[16] == "h08_w0"
    assert result.hour_workingday.iloc[17] == "h08_w1"


def test_full_schema_has_20_features_and_expected_groups():
    source = _features()
    result = build_engineered_features(source, _metadata(source))
    assert tuple(result.columns) == FEATURE_ORDER == ALL_FEATURE_COLUMNS
    assert len(RAW_ORDER) == 11 and len(ENGINEERED_FEATURES) == 9 and result.shape == (72, 20)
    assert len(CATEGORICAL_FEATURES) == 7
    assert len(BINARY_FEATURES) == 5
    assert len(NUMERICAL_FEATURES) == 8
    assert str(result.day_period.dtype) == "category"
    assert str(result.hour_workingday.dtype) == "category"


def test_raw_features_index_and_input_are_preserved_without_mutation():
    source = _features()
    before = source.copy(deep=True)
    result = build_engineered_features(source, _metadata(source))
    assert source.equals(before)
    assert result.index.equals(source.index)
    pd.testing.assert_frame_equal(result.loc[:, RAW_ORDER], source)


def test_calendar_metadata_weekday_hour_and_date_are_checked():
    source = _features()
    metadata = _metadata(source)
    assert validate_calendar_consistency(source, metadata) == 0
    bad = metadata.copy()
    bad.iloc[0, bad.columns.get_loc("dteday")] += pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="không nhất quán"):
        validate_calendar_consistency(source, bad)


def test_engineered_validator_rejects_bad_order_nan_and_wrong_flag():
    source = _features()
    result = build_engineered_features(source)
    with pytest.raises(ValueError, match="20 cột"):
        validate_engineered_features(result.iloc[:, ::-1])
    broken = result.copy()
    broken.loc[broken.index[0], "month_sin"] = np.nan
    with pytest.raises(ValueError, match="thiếu"):
        validate_engineered_features(broken)
    broken = result.copy()
    broken.loc[broken.index[0], "is_rush_hour"] = 1 - broken.loc[broken.index[0], "is_rush_hour"]
    with pytest.raises(ValueError, match="is_rush_hour"):
        validate_engineered_features(broken)


def test_feature_creation_is_deterministic_and_target_is_not_an_argument():
    source = _features()
    first = build_engineered_features(source)
    second = build_engineered_features(source.copy(deep=True))
    pd.testing.assert_frame_equal(first, second)
    assert "cnt" not in first.columns and "casual" not in first.columns and "registered" not in first.columns


def test_peak_window_evidence_summarizes_only_rows_passed_as_train():
    features = _features()
    target = pd.Series(np.arange(len(features), dtype=float), index=features.index, name="cnt")
    result = summarize_peak_windows(features, target)
    assert result.group_name.tolist() == [
        "workingday_morning_07_09", "workingday_evening_16_19", "workingday_other_hours",
        "nonworking_peak_12_16", "nonworking_other_hours",
    ]
    assert result.observation_count.sum() == len(features)
    assert set(result.columns) == {
        "group_name", "workingday", "hour_range", "observation_count", "mean_cnt",
        "median_cnt", "std_cnt", "min_cnt", "max_cnt",
    }


def test_summary_has_nine_rows_and_preserves_student_decisions_on_rerun(tmp_path):
    features = build_engineered_features(_features())
    path = tmp_path / "feature_engineering_summary.csv"
    first = build_feature_engineering_summary(features, existing_path=path)
    assert len(first) == 9
    assert first.feature_name.tolist() == list(ENGINEERED_FEATURES)
    first.loc[0, "student_decision"] = "giữ để kiểm thử"
    first.loc[0, "review_status"] = "approved_by_group"
    first.to_csv(path, index=False)
    second = build_feature_engineering_summary(features, existing_path=path)
    assert second.loc[0, "student_decision"] == "giữ để kiểm thử"
    assert second.loc[0, "review_status"] == "approved_by_group"


def test_summary_marks_changed_rule_for_new_review(tmp_path):
    features = build_engineered_features(_features())
    path = tmp_path / "summary.csv"
    first = build_feature_engineering_summary(features, existing_path=path)
    first.loc[0, "formula_or_rule"] = "old rule"
    first.loc[0, "student_decision"] = "keep"
    first.loc[0, "review_status"] = "approved_by_group"
    first.to_csv(path, index=False)
    second = build_feature_engineering_summary(features, existing_path=path)
    assert second.loc[0, "student_decision"] == "keep"
    assert second.loc[0, "review_status"] == "pending_student_review_evidence_changed"


def test_engineered_schema_keeps_review_pending_and_no_encoding():
    features = build_engineered_features(_features())
    schema = build_engineered_schema(features)
    assert schema["all_feature_columns"] == list(FEATURE_ORDER)
    assert schema["review_status"] == "pending_student_review"
    assert schema["encoding_applied"] is False and schema["scaling_applied"] is False
    assert schema["leakage_controls"]["feature_functions_accept_target"] is False


def test_strict_json_export_writes_three_outputs_to_test_directory(tmp_path):
    train = build_engineered_features(_features())
    metadata = _metadata(_features())
    target = pd.Series(np.arange(len(train)), index=train.index, name="cnt")
    summary = build_feature_engineering_summary(train, existing_path=tmp_path / "none.csv")
    schema = build_engineered_schema(train)
    peak = summarize_peak_windows(_features(), target)
    splits = {name: train for name in ("train", "validation", "test")}
    originals = {name: _features() for name in splits}
    metadatas = {name: metadata for name in splits}
    targets = {name: target for name in splits}
    report = build_feature_engineering_report(
        originals, splits, metadatas, targets, summary, peak, schema, {"input.csv": {"before": "a", "after": "a", "unchanged": True}}
    )
    export_feature_engineering_outputs(summary, schema, peak, report, output_dir=tmp_path)
    report_text = (tmp_path / "feature_engineering_report.json").read_text(encoding="utf-8")
    loaded = json.loads(report_text, parse_constant=lambda value: pytest.fail(value))
    assert loaded["status"]["academic_review_complete"] is False
    assert pd.read_csv(tmp_path / "feature_engineering_summary.csv").shape[0] == 9
    assert pd.read_csv(tmp_path / "peak_window_evidence.csv").shape[0] == 5
    assert json.loads((tmp_path / "engineered_feature_schema.json").read_text(encoding="utf-8"))["review_status"] == "pending_student_review"


def test_plot_functions_create_pngs_from_formula_and_train_examples(tmp_path):
    cycle_path = tmp_path / "01_cyclical_encoding.png"
    peak_path = tmp_path / "02_peak_hour_features.png"
    cycle = plot_cyclical_encoding(cycle_path)
    import matplotlib.pyplot as plt

    plt.close(cycle)
    train = _features()
    target = pd.Series(np.arange(len(train)), index=train.index, name="cnt")
    peak = plot_peak_hour_features(train, target, peak_path)
    plt.close(peak)
    assert cycle_path.is_file() and cycle_path.stat().st_size > 0
    assert peak_path.is_file() and peak_path.stat().st_size > 0
