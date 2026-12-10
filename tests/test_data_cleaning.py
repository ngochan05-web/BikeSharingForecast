"""Kiểm thử Bước 3 bằng dữ liệu nhỏ tự tạo, không phải dữ liệu nghiên cứu."""

import json

import pandas as pd
import pytest

import src.data_cleaning as cleaning


def sample_raw(hours=(0, 1, 2), counts=(3, 5, 7)) -> pd.DataFrame:
    size = len(hours)
    casual = list(range(1, size + 1))
    registered = [count - c for count, c in zip(counts, casual)]
    return pd.DataFrame(
        {
            "instant": range(1, size + 1),
            "dteday": ["2011-01-01"] * size,
            "season": [1] * size,
            "yr": [0] * size,
            "mnth": [1] * size,
            "hr": list(hours),
            "holiday": [0] * size,
            "weekday": [6] * size,
            "workingday": [0] * size,
            "weathersit": [1] * size,
            "temp": [0.2] * size,
            "atemp": [0.2] * size,
            "hum": [0.8] * size,
            "windspeed": [0.1] * size,
            "casual": casual,
            "registered": registered,
            "cnt": list(counts),
        }
    )


def test_valid_data_is_kept_and_input_is_unchanged() -> None:
    raw = sample_raw()
    original = raw.copy(deep=True)
    cleaned = cleaning.clean_data(raw)
    assert len(cleaned) == len(raw)
    assert cleaned["cnt"].tolist() == raw["cnt"].tolist()
    pd.testing.assert_frame_equal(raw, original)


def test_standardize_types_and_timestamp() -> None:
    cleaned = cleaning.standardize_data_types(sample_raw())
    assert str(cleaned["dteday"].dtype).startswith("datetime64")
    assert str(cleaned["timestamp"].dtype).startswith("datetime64")
    assert cleaned.shape[1] == 18


def test_sorting_uses_timestamp() -> None:
    raw = sample_raw(hours=(2, 0, 1), counts=(7, 3, 5))
    cleaned = cleaning.standardize_data_types(raw)
    assert cleaned["hr"].tolist() == [0, 1, 2]
    assert cleaned["timestamp"].is_monotonic_increasing


def test_invalid_timestamp_is_detected() -> None:
    raw = sample_raw()
    raw.loc[0, "dteday"] = "invalid"
    with pytest.raises(ValueError, match="timestamp"):
        cleaning.standardize_data_types(raw)


def test_missing_hour_detected_without_fill() -> None:
    raw = sample_raw(hours=(0, 2), counts=(3, 7))
    table, summary = cleaning.inspect_missing_timestamps(raw)
    assert summary["missing_hour_count"] == 1
    assert str(table.iloc[0]["timestamp"]) == "2011-01-01 01:00:00"
    assert len(raw) == 2


def test_duplicate_detection() -> None:
    raw = sample_raw()
    duplicated = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    report = cleaning.inspect_duplicates(duplicated)
    assert report["fully_duplicated_rows"] == 1
    assert report["duplicated_instant"] == 1
    assert report["duplicated_timestamp"] == 1


def test_out_of_domain_is_detected_and_cleaning_stops() -> None:
    raw = sample_raw()
    raw.loc[0, "season"] = 9
    domains = cleaning.validate_value_domains(raw)
    assert domains["season"]["invalid_count"] == 1
    with pytest.raises(ValueError, match="domain_errors"):
        cleaning.clean_data(raw)


def test_target_identity_error_is_detected() -> None:
    raw = sample_raw()
    raw.loc[0, "cnt"] = 99
    with pytest.raises(ValueError, match="target_identity_errors"):
        cleaning.clean_data(raw)


def test_iqr_calculation_is_exact() -> None:
    dataframe = pd.DataFrame({"cnt": [0, 1, 2, 3, 100]})
    result = cleaning.detect_outliers_iqr(dataframe, columns=["cnt"]).iloc[0]
    assert result["q1"] == 1
    assert result["q3"] == 3
    assert result["iqr"] == 2
    assert result["lower_bound"] == -2
    assert result["upper_bound"] == 6
    assert result["above_upper_count"] == 1


def test_high_valid_cnt_is_not_removed() -> None:
    raw = sample_raw(counts=(3, 5, 900))
    raw.loc[2, "registered"] = 897
    cleaned = cleaning.clean_data(raw)
    assert 900 in cleaned["cnt"].tolist()
    assert len(cleaned) == 3


def test_iqr_handles_empty_or_nonfinite_column() -> None:
    empty = pd.DataFrame({"cnt": pd.Series(dtype="float64")})
    result = cleaning.detect_outliers_iqr(empty, columns=["cnt"]).iloc[0]
    assert result["valid_count"] == 0
    assert result["outlier_count"] == 0


def test_save_and_reload_cleaned_data(tmp_path) -> None:
    cleaned = cleaning.clean_data(sample_raw())
    path = tmp_path / "cleaned.csv"
    cleaning.save_cleaned_data(cleaned, path)
    reloaded = pd.read_csv(path, parse_dates=["dteday", "timestamp"])
    assert reloaded.shape == cleaned.shape
    assert str(reloaded["timestamp"].dtype).startswith("datetime64")


def test_cleaning_report_is_strict_json() -> None:
    raw = sample_raw()
    cleaned = cleaning.clean_data(raw)
    before = cleaning.build_quality_report(raw)
    after = cleaning.build_quality_report(cleaned)
    _, missing = cleaning.inspect_missing_timestamps(cleaned)
    outliers = cleaning.detect_outliers_iqr(cleaned)
    decisions = cleaning.build_cleaning_decisions(missing, outliers, len(raw))
    report = cleaning.build_cleaning_report(
        raw, cleaned, before, after, missing, outliers, decisions,
        {"hour.csv": "abc"}, {"hour.csv": "abc"},
    )
    encoded = json.dumps(report, allow_nan=False)
    assert json.loads(encoded)["raw_checksums_match"] is True


def test_cleaning_is_reproducible() -> None:
    raw = sample_raw(hours=(2, 0, 1), counts=(7, 3, 5))
    first = cleaning.clean_data(raw)
    second = cleaning.clean_data(raw)
    pd.testing.assert_frame_equal(first, second)


def test_each_cnt_value_is_preserved_by_instant() -> None:
    raw = sample_raw(hours=(2, 0, 1), counts=(7, 3, 5))
    cleaned = cleaning.clean_data(raw)
    before = raw.set_index("instant")["cnt"].sort_index()
    after = cleaned.set_index("instant")["cnt"].sort_index()
    pd.testing.assert_series_equal(before, after)

