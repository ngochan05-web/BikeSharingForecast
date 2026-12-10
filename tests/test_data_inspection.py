"""Kiểm thử phần mềm bằng dữ liệu nhỏ tự tạo, không phải dữ liệu nghiên cứu."""

import json

import pandas as pd
import pytest

from src.data_inspection import (
    build_column_summary,
    build_descriptive_statistics,
    build_quality_report,
    build_timestamp,
    save_outputs,
)


def sample_dataframe() -> pd.DataFrame:
    """Dữ liệu giả tối thiểu chỉ dùng để kiểm thử hành vi của hàm."""
    return pd.DataFrame(
        {
            "instant": [1, 2, 3],
            "dteday": ["2011-01-01", "2011-01-01", "2011-01-01"],
            "season": [1, 1, 1],
            "yr": [0, 0, 0],
            "mnth": [1, 1, 1],
            "hr": [0, 1, 2],
            "holiday": [0, 0, 0],
            "weekday": [6, 6, 6],
            "workingday": [0, 0, 0],
            "weathersit": [1, 1, 2],
            "temp": [0.2, 0.3, 0.4],
            "atemp": [0.2, 0.3, 0.4],
            "hum": [0.8, 0.7, 0.6],
            "windspeed": [0.0, 0.1, 0.2],
            "casual": [1, 2, 3],
            "registered": [2, 3, 4],
            "cnt": [3, 5, 7],
        }
    )


def test_build_timestamp_normal_and_preserves_input() -> None:
    dataframe = sample_dataframe()
    original = dataframe.copy(deep=True)
    timestamps = build_timestamp(dataframe)
    assert str(timestamps.iloc[0]) == "2011-01-01 00:00:00"
    assert str(timestamps.iloc[-1]) == "2011-01-01 02:00:00"
    assert timestamps.index.equals(dataframe.index)
    pd.testing.assert_frame_equal(dataframe, original)


@pytest.mark.parametrize(
    ("date_value", "hour_value"),
    [("not-a-date", 1), ("2011-01-01", 24), ("2011-01-01", 1.5)],
)
def test_build_timestamp_invalid_values_become_nat(date_value, hour_value) -> None:
    dataframe = sample_dataframe().iloc[:1].copy()
    dataframe.loc[0, "dteday"] = date_value
    if isinstance(hour_value, float) and not hour_value.is_integer():
        dataframe["hr"] = dataframe["hr"].astype("float64")
    dataframe.loc[0, "hr"] = hour_value
    assert pd.isna(build_timestamp(dataframe).iloc[0])


def test_column_summary_with_missing_value() -> None:
    dataframe = sample_dataframe()
    dataframe.loc[1, "temp"] = pd.NA
    summary = build_column_summary(dataframe).set_index("column_name")
    assert len(summary) == 17
    assert summary.loc["temp", "missing_count"] == 1
    assert summary.loc["temp", "non_null_count"] == 2
    assert summary.loc["temp", "missing_percentage"] == pytest.approx(100 / 3)
    assert (summary["non_null_count"] + summary["missing_count"] == 3).all()


def test_column_summary_empty_dataframe_avoids_division_by_zero() -> None:
    dataframe = sample_dataframe().iloc[0:0]
    summary = build_column_summary(dataframe)
    assert len(summary) == 17
    assert (summary["total_rows"] == 0).all()
    assert (summary["missing_percentage"] == 0.0).all()


def test_descriptive_statistics_contains_required_metrics() -> None:
    statistics = build_descriptive_statistics(sample_dataframe())
    assert {"count", "mean", "std", "min", "25%", "50%", "75%", "max"}.issubset(
        statistics.columns
    )
    assert statistics.loc["cnt", "50%"] == 5
    assert statistics.loc["cnt", "variable_group"] == "target_quantitative"


def test_quality_report_detects_duplicates_missing_hour_and_bad_identity() -> None:
    dataframe = sample_dataframe().drop(index=1).copy()
    duplicate = dataframe.iloc[[0]].copy()
    duplicate["instant"] = 1
    dataframe = pd.concat([dataframe, duplicate], ignore_index=True)
    dataframe.loc[1, "cnt"] = 99
    report = build_quality_report(dataframe)
    assert report["duplicates"]["duplicated_instant"] == 1
    assert report["duplicates"]["duplicated_timestamp"] == 1
    assert report["time_series"]["missing_hour_count"] == 1
    assert report["target_checks"]["identity_mismatch_count"] == 1


def test_quality_report_detects_out_of_domain_value() -> None:
    dataframe = sample_dataframe()
    dataframe.loc[0, "season"] = 9
    dataframe.loc[1, "hum"] = 1.5
    report = build_quality_report(dataframe)
    assert report["domain_checks"]["season"]["invalid_count"] == 1
    assert report["domain_checks"]["hum"]["invalid_count"] == 1


def test_quality_report_handles_empty_dataframe() -> None:
    report = build_quality_report(sample_dataframe().iloc[0:0])
    assert report["overview"]["row_count"] == 0
    assert report["time_series"]["expected_calendar_hour_count"] == 0
    assert report["time_series"]["missing_hour_percentage"] == 0.0


def test_json_output_is_strict_and_valid(tmp_path, monkeypatch) -> None:
    import src.data_inspection as module

    monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(module, "COLUMN_SUMMARY_PATH", tmp_path / "columns.csv")
    monkeypatch.setattr(module, "DESCRIPTIVE_STATISTICS_PATH", tmp_path / "stats.csv")
    monkeypatch.setattr(module, "DATA_QUALITY_REPORT_PATH", tmp_path / "quality.json")

    dataframe = sample_dataframe()
    save_outputs(
        build_column_summary(dataframe),
        build_descriptive_statistics(dataframe),
        build_quality_report(dataframe),
    )
    parsed = json.loads((tmp_path / "quality.json").read_text(encoding="utf-8"))
    assert parsed["overview"]["row_count"] == 3

