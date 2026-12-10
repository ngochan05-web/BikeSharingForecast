"""Kiểm thử chia thời gian trên dữ liệu nhỏ độc lập với nghiên cứu thật."""

import json

import pandas as pd
import pytest

from src.data_splitting import (
    CATEGORICAL_FEATURES,
    FEATURE_ORDER,
    SPLIT_NAMES,
    build_feature_schema,
    build_split_summary,
    export_reports,
    load_temporal_boundaries,
    separate_features_target,
    split_data_by_time,
    validate_cleaned_input,
    validate_data_splits,
    validate_no_target_leakage,
)


def _small_frame() -> pd.DataFrame:
    """Sáu hàng kiểm thử, hai timestamp trong mỗi ngày và không có giờ bù."""
    timestamps = pd.to_datetime([
        "2020-01-01 00:00", "2020-01-01 01:00",
        "2020-01-02 00:00", "2020-01-02 01:00",
        "2020-01-03 00:00", "2020-01-03 01:00",
    ])
    frame = pd.DataFrame({
        "instant": range(1, 7), "dteday": timestamps.normalize(),
        "season": [1] * 6, "yr": [0] * 6, "mnth": [1] * 6,
        "hr": timestamps.hour, "holiday": [0] * 6,
        "weekday": [3, 3, 4, 4, 5, 5], "workingday": [1] * 4 + [0] * 2,
        "weathersit": [1] * 6, "temp": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        "atemp": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "hum": [0.4] * 6,
        "windspeed": [0.2] * 6, "casual": [1] * 6, "registered": [2] * 6,
        "cnt": [3] * 6, "timestamp": timestamps,
    })
    return frame


def _boundaries() -> dict[str, dict[str, object]]:
    return {
        "train": {"start": "2020-01-01 00:00:00", "end": "2020-01-01 23:00:00", "row_count": 2},
        "validation": {"start": "2020-01-02 00:00:00", "end": "2020-01-02 23:00:00", "row_count": 2},
        "test": {"start": "2020-01-03 00:00:00", "end": "2020-01-03 23:00:00", "row_count": 2},
    }


def test_load_boundaries_reads_scope_json(tmp_path):
    path = tmp_path / "scope.json"
    path.write_text(json.dumps({"boundaries": {"regions": _boundaries()}}), encoding="utf-8")
    actual = load_temporal_boundaries(path)
    assert tuple(actual) == SPLIT_NAMES
    assert actual["validation"]["start_timestamp"] == pd.Timestamp("2020-01-02")


def test_load_boundaries_rejects_overlap(tmp_path):
    regions = _boundaries()
    regions["validation"]["start"] = "2020-01-01 23:00:00"
    path = tmp_path / "scope.json"
    path.write_text(json.dumps({"boundaries": {"regions": regions}}), encoding="utf-8")
    with pytest.raises(ValueError, match="chồng lấn"):
        load_temporal_boundaries(path)


def test_load_boundaries_rejects_timezone_aware(tmp_path):
    regions = _boundaries()
    regions["train"]["start"] = "2020-01-01T00:00:00+07:00"
    path = tmp_path / "scope.json"
    path.write_text(json.dumps({"boundaries": {"regions": regions}}), encoding="utf-8")
    with pytest.raises(ValueError, match="không gắn múi giờ"):
        load_temporal_boundaries(path)


def test_split_is_temporal_complete_and_does_not_mutate_input():
    frame = _small_frame()
    before = frame.copy(deep=True)
    splits = split_data_by_time(frame, _boundaries())
    assert [len(splits[name]) for name in SPLIT_NAMES] == [2, 2, 2]
    assert splits["train"].timestamp.max() < splits["validation"].timestamp.min()
    assert splits["validation"].timestamp.max() < splits["test"].timestamp.min()
    assert frame.equals(before)
    assert validate_data_splits(frame, splits, _boundaries())["reconstruction_matches"]
    repeated = split_data_by_time(frame, _boundaries())
    assert all(splits[name].equals(repeated[name]) for name in SPLIT_NAMES)


def test_split_does_not_split_a_calendar_day():
    frame = _small_frame()
    bad = _boundaries()
    bad["train"]["end"] = "2020-01-02 00:00:00"
    bad["train"]["row_count"] = 3
    with pytest.raises(ValueError, match="chia hoặc chồng lấn một ngày"):
        split_data_by_time(frame, bad)


def test_split_rejects_count_mismatch():
    bad = _boundaries()
    bad["train"]["row_count"] = 3
    with pytest.raises(ValueError, match="khác scope"):
        split_data_by_time(_small_frame(), bad)


def test_split_rejects_out_of_boundary_rows():
    frame = _small_frame()
    frame.loc[len(frame)] = frame.iloc[-1]
    frame.loc[6, "instant"] = 7
    frame.loc[6, "timestamp"] = pd.Timestamp("2020-01-04 00:00")
    frame.loc[6, "dteday"] = pd.Timestamp("2020-01-04")
    frame.loc[6, "hr"] = 0
    with pytest.raises(ValueError, match="bao phủ đúng dữ liệu"):
        split_data_by_time(frame, _boundaries())


def test_validate_input_rejects_bad_timestamp_type():
    frame = _small_frame()
    frame["timestamp"] = frame["timestamp"].astype(str)
    with pytest.raises(TypeError, match="parse_dates"):
        validate_cleaned_input(frame)


def test_validate_input_rejects_unsorted_or_duplicate_timestamp():
    frame = _small_frame()
    unsorted = frame.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="sắp xếp tăng dần"):
        validate_cleaned_input(unsorted)
    duplicate = frame.copy()
    duplicate.loc[1, "timestamp"] = duplicate.loc[0, "timestamp"]
    with pytest.raises(ValueError, match="timestamp trùng"):
        validate_cleaned_input(duplicate)


def test_validate_input_rejects_missing_infinite_and_bad_target():
    frame = _small_frame()
    frame.loc[0, "temp"] = float("inf")
    with pytest.raises(ValueError, match="Infinity"):
        validate_cleaned_input(frame)
    frame = _small_frame()
    frame.loc[0, "cnt"] = 4
    with pytest.raises(ValueError, match="cnt = casual"):
        validate_cleaned_input(frame)


def test_feature_schema_and_leakage_allowlist():
    frame = _small_frame()
    schema = build_feature_schema(frame)
    assert schema["feature_order"] == list(FEATURE_ORDER)
    assert schema["categorical_features"] == list(CATEGORICAL_FEATURES)
    assert schema["review_status"] == "pending_student_review"
    assert validate_no_target_leakage(frame.loc[:, FEATURE_ORDER])
    with pytest.raises(ValueError, match="cột thừa"):
        validate_no_target_leakage(frame.loc[:, (*FEATURE_ORDER, "cnt")])


def test_separate_features_target_keeps_alignment_metadata_separate():
    split = split_data_by_time(_small_frame(), _boundaries())
    separated = separate_features_target(split)
    for name in SPLIT_NAMES:
        X, y, metadata = (separated[name][key] for key in ("X", "y", "metadata"))
        assert tuple(X.columns) == FEATURE_ORDER
        assert "cnt" not in X and "instant" not in X
        assert tuple(metadata.columns) == ("instant", "dteday", "timestamp")
        assert X.index.equals(y.index) and X.index.equals(metadata.index)
        assert y.equals(split[name]["cnt"])


def test_split_summary_only_contains_structure_and_coverage():
    split = split_data_by_time(_small_frame(), _boundaries())
    summary = build_split_summary(split, load_temporal_boundaries_from_test(), 6)
    assert summary.split_name.tolist() == list(SPLIT_NAMES)
    assert summary.row_count.sum() == 6
    assert "mean" not in summary and "cnt" not in summary
    assert (summary.missing_hours == 22).all()


def load_temporal_boundaries_from_test():
    """Parser convenience for inline date boundaries used only by this test."""
    from src.data_splitting import _parse_naive_timestamp

    result = {}
    for name, values in _boundaries().items():
        result[name] = {
            **values,
            "start_timestamp": _parse_naive_timestamp(values["start"], f"{name}.start"),
            "end_timestamp": _parse_naive_timestamp(values["end"], f"{name}.end"),
        }
    return result


def test_exported_json_is_strict_and_uses_null_for_nonfinite(tmp_path):
    frame = _small_frame()
    boundaries = load_temporal_boundaries_from_test()
    splits = split_data_by_time(frame, boundaries)
    separated = separate_features_target(splits)
    schema = build_feature_schema(frame)
    checks = validate_data_splits(frame, splits, boundaries)
    report = {
        "shape": [len(frame), frame.shape[1]],
        "unknown_stat": float("nan"),
        "shapes": {name: list(separated[name]["X"].shape) for name in SPLIT_NAMES},
        "integrity": checks,
    }
    from src.data_splitting import _json_safe

    report = _json_safe(report)
    summary = build_split_summary(splits, boundaries, len(frame))
    # Export uses project config paths; test JSON's strict serialization separately
    # to avoid writing synthetic research-like outputs into the real output folder.
    export_reports(schema, summary, report, tmp_path)
    text = (tmp_path / "split_report.json").read_text(encoding="utf-8")
    assert json.loads(text, parse_constant=lambda value: pytest.fail(value))["unknown_stat"] is None
    assert json.loads((tmp_path / "feature_schema.json").read_text(encoding="utf-8"))["review_status"] == "pending_student_review"
    assert pd.read_csv(tmp_path / "split_summary.csv").shape[0] == 3
    assert summary.shape[0] == 3
