"""Kiểm thử phần A EDA bằng dữ liệu nhỏ tự tạo, không phải dữ liệu nghiên cứu."""

import json

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.eda_reporting import (
    FEATURE_COLUMNS, OBSERVATION_COLUMNS, build_eda_observations,
    build_feature_evidence, collect_eda_evidence, validate_eda_outputs,
)

from src.eda import (
    determine_temporal_boundaries,
    plot_temperature_demand,
    summarize_calendar_consistency,
    summarize_binned_demand,
    summarize_correlation_matrices,
    summarize_correlations,
    summarize_grouped_demand,
    summarize_holiday_hourly_demand,
    summarize_workingday_hourly_demand,
    summarize_hourly_demand,
    summarize_target,
    summarize_temporal_demand,
    summarize_weekday_hour,
    save_figure,
    select_eda_scope,
)


def temporal_sample(days: int = 10, hours_per_day: int = 2) -> pd.DataFrame:
    timestamps = [
        pd.Timestamp("2020-01-01") + pd.Timedelta(days=day, hours=hour)
        for day in range(days)
        for hour in range(hours_per_day)
    ]
    return pd.DataFrame({"timestamp": timestamps, "cnt": range(len(timestamps))})


def test_boundaries_cover_all_rows_and_approximate_ratios() -> None:
    dataframe = temporal_sample()
    result = determine_temporal_boundaries(dataframe)
    regions = result["regions"]
    assert sum(region["row_count"] for region in regions.values()) == len(dataframe)
    assert regions["train"]["actual_ratio"] == pytest.approx(0.6)
    assert regions["validation"]["actual_ratio"] == pytest.approx(0.2)
    assert regions["test"]["actual_ratio"] == pytest.approx(0.2)


def test_boundaries_do_not_split_same_date() -> None:
    dataframe = temporal_sample(days=11, hours_per_day=3)
    boundaries = determine_temporal_boundaries(dataframe)
    train_end = pd.Timestamp(boundaries["train_end_date"])
    validation_end = pd.Timestamp(boundaries["validation_end_date"])
    dates = dataframe.timestamp.dt.normalize()
    labels = pd.Series("test", index=dataframe.index)
    labels.loc[dates <= validation_end] = "validation"
    labels.loc[dates <= train_end] = "train"
    assert labels.groupby(dates).nunique().max() == 1


def test_scope_contains_train_only_and_returns_copy() -> None:
    dataframe = temporal_sample()
    original = dataframe.copy(deep=True)
    boundaries = determine_temporal_boundaries(dataframe)
    scope = select_eda_scope(dataframe, boundaries)
    assert scope.timestamp.max().normalize() <= pd.Timestamp(boundaries["train_end_date"])
    assert len(scope) == boundaries["regions"]["train"]["row_count"]
    scope.loc[scope.index[0], "cnt"] = -1
    pd.testing.assert_frame_equal(dataframe, original)


def test_boundaries_do_not_depend_on_target_values() -> None:
    dataframe = temporal_sample()
    first = determine_temporal_boundaries(dataframe)
    dataframe["cnt"] = dataframe["cnt"] * -999
    second = determine_temporal_boundaries(dataframe)
    assert first == second


def test_empty_dataframe_is_rejected() -> None:
    with pytest.raises(ValueError, match="rỗng"):
        determine_temporal_boundaries(pd.DataFrame({"timestamp": pd.Series(dtype="datetime64[ns]")}))


def test_invalid_ratios_are_rejected() -> None:
    with pytest.raises(ValueError, match="Tỷ lệ"):
        determine_temporal_boundaries(temporal_sample(), 0.8, 0.3)


def test_save_figure_creates_png_with_labels(tmp_path) -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [1, 2])
    ax.set(title="Tiêu đề", xlabel="Trục X", ylabel="Trục Y")
    path = tmp_path / "figure.png"
    save_figure(fig, path)
    assert path.is_file()
    assert path.stat().st_size > 0


def test_scope_report_can_be_serialized_strictly() -> None:
    dataframe = temporal_sample()
    boundaries = determine_temporal_boundaries(dataframe)
    encoded = json.dumps(boundaries, allow_nan=False)
    assert json.loads(encoded)["total_rows"] == len(dataframe)


def test_summarize_target_metrics_and_no_mutation() -> None:
    dataframe = pd.DataFrame({"cnt": [1, 2, 3, 4]})
    original = dataframe.copy(deep=True)
    row = summarize_target(dataframe).iloc[0]
    assert row["count"] == 4
    assert row["mean"] == pytest.approx(2.5)
    assert row["median"] == pytest.approx(2.5)
    assert row["q1"] == pytest.approx(1.75)
    assert row["q3"] == pytest.approx(3.25)
    assert row["iqr"] == pytest.approx(1.5)
    assert row["std"] == pytest.approx(pd.Series([1, 2, 3, 4]).std(ddof=1))
    pd.testing.assert_frame_equal(dataframe, original)


def test_summarize_target_rejects_empty_and_missing_column() -> None:
    with pytest.raises(ValueError):
        summarize_target(pd.DataFrame({"cnt": []}))
    with pytest.raises(KeyError):
        summarize_target(pd.DataFrame({"x": [1]}))


def test_temporal_summary_counts_missing_hour_without_zero_demand() -> None:
    dataframe = pd.DataFrame({
        "timestamp": pd.to_datetime(["2020-01-01 00:00", "2020-01-01 02:00"]),
        "cnt": [10, 20],
    })
    daily, monthly = summarize_temporal_demand(dataframe)
    assert daily.loc[0, "observed_total"] == 30
    assert daily.loc[0, "observed_hours"] == 2
    assert daily.loc[0, "missing_hours"] == 22
    assert monthly.loc[0, "expected_hours"] == 3
    assert monthly.loc[0, "observed_mean"] == 15


def test_hourly_summary_preserves_nan_for_unobserved_hours() -> None:
    dataframe = pd.DataFrame({"hr": [0, 0, 2], "cnt": [1, 3, 8]})
    result = summarize_hourly_demand(dataframe).set_index("hour")
    assert result.loc[0, "mean"] == 2
    assert result.loc[1, "count"] == 0
    assert pd.isna(result.loc[1, "mean"])


def test_weekday_hour_pivots_are_7_by_24_and_keep_mean_nan() -> None:
    dataframe = pd.DataFrame({
        "dteday": pd.to_datetime(["2020-01-05", "2020-01-06"]),
        "weekday": [0, 1], "hr": [0, 1], "cnt": [5, 9],
    })
    mean, count = summarize_weekday_hour(dataframe)
    assert mean.shape == (7, 24)
    assert count.shape == (7, 24)
    assert pd.isna(mean.loc[0, 1])
    assert count.to_numpy().sum() == 2


def test_grouped_summary_metrics_expected_empty_group_and_no_mutation() -> None:
    dataframe = pd.DataFrame({"season": [1, 1, 2], "cnt": [10, 20, 30]})
    original = dataframe.copy(deep=True)
    result = summarize_grouped_demand(dataframe, "season", (1, 2, 3)).set_index("group")
    assert result["count"].sum() == 3
    assert result.loc[1, "mean"] == 15
    assert result.loc[1, "q1"] == pytest.approx(12.5)
    assert result.loc[1, "percentage"] == pytest.approx(200 / 3)
    assert pd.isna(result.loc[2, "std"])
    assert result.loc[3, "count"] == 0
    assert pd.isna(result.loc[3, "mean"])
    pd.testing.assert_frame_equal(dataframe, original)


def test_grouped_summary_rejects_empty_or_missing_columns() -> None:
    with pytest.raises(ValueError):
        summarize_grouped_demand(pd.DataFrame({"season": [], "cnt": []}), "season")
    with pytest.raises(KeyError):
        summarize_grouped_demand(pd.DataFrame({"cnt": [1]}), "season")
    with pytest.raises(KeyError):
        summarize_grouped_demand(pd.DataFrame({"season": [1]}), "season")


def test_correlations_match_perfect_linear_and_rank_relationships() -> None:
    dataframe = pd.DataFrame({"temp": [1, 2, 3, 4], "cnt": [2, 4, 6, 8]})
    original = dataframe.copy(deep=True)
    row = summarize_correlations(dataframe, features=("temp",)).iloc[0]
    assert row["pearson"] == pytest.approx(1.0)
    assert row["spearman"] == pytest.approx(1.0)
    assert row["sample_count"] == 4
    assert row["status"] == "ok"
    pd.testing.assert_frame_equal(dataframe, original)


def test_correlations_keep_undefined_for_constant_or_insufficient_data() -> None:
    constant = summarize_correlations(
        pd.DataFrame({"temp": [1, 1, 1], "cnt": [2, 3, 4]}), features=("temp",)
    ).iloc[0]
    assert constant["status"] == "constant"
    assert pd.isna(constant["pearson"])
    short = summarize_correlations(
        pd.DataFrame({"temp": [1], "cnt": [2]}), features=("temp",)
    ).iloc[0]
    assert short["status"] == "insufficient_data"
    assert pd.isna(short["spearman"])


def test_binned_summary_preserves_empty_bin_mean_as_nan() -> None:
    dataframe = pd.DataFrame({"temp": [0.0, 0.1, 0.9, 1.0], "cnt": [1, 3, 9, 11]})
    result = summarize_binned_demand(dataframe, "temp", bin_count=4)
    assert result["count"].sum() == 4
    assert (result["count"] == 0).any()
    assert result.loc[result["count"].eq(0), "mean_cnt"].isna().all()


def test_weather_scatter_has_title_labels_and_does_not_mutate_input() -> None:
    dataframe = pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=4, freq="h"),
        "temp": [0.1, 0.2, 0.3, 0.4], "cnt": [1, 2, 4, 8],
    })
    original = dataframe.copy(deep=True)
    binned = summarize_binned_demand(dataframe, "temp", bin_count=2)
    correlations = summarize_correlations(dataframe, features=("temp",))
    fig = plot_temperature_demand(dataframe, binned, correlations)
    ax = fig.axes[0]
    assert ax.get_title()
    assert ax.get_xlabel() == "Nhiệt độ chuẩn hóa"
    assert ax.get_ylabel() == "Số lượt thuê xe mỗi giờ"
    plt.close(fig)
    pd.testing.assert_frame_equal(dataframe, original)


def calendar_sample() -> pd.DataFrame:
    return pd.DataFrame({
        "dteday": pd.to_datetime(["2020-01-05", "2020-01-06", "2020-01-07"]),
        "weekday": [0, 1, 2], "holiday": [0, 0, 1], "workingday": [0, 1, 0],
        "hr": [8, 8, 17], "cnt": [10, 20, 30],
    })


def test_calendar_consistency_and_binary_hourly_grids() -> None:
    dataframe = calendar_sample()
    checks = summarize_calendar_consistency(dataframe)
    assert checks == {"weekday_mismatch_count": 0, "workingday_mismatch_count": 0,
                      "holiday_workingday_conflict_count": 0}
    summary, hourly = summarize_workingday_hourly_demand(dataframe)
    assert summary["count"].sum() == 3
    assert hourly.shape[0] == 48
    assert hourly["count"].sum() == 3
    empty = hourly.loc[(hourly["workingday"] == 1) & (hourly["hr"] == 0)].iloc[0]
    assert empty["count"] == 0 and pd.isna(empty["mean"])


def test_holiday_summary_days_coverage_and_hourly_counts() -> None:
    summary, hourly = summarize_holiday_hourly_demand(calendar_sample())
    holiday = summary.set_index("group").loc[1]
    assert holiday["count"] == 1
    assert holiday["unique_days"] == 1
    assert holiday["expected_hours"] == 24
    assert holiday["coverage_rate"] == pytest.approx(1 / 24)
    assert hourly["count"].sum() == 3


def test_correlation_matrices_are_symmetric_and_count_pairs() -> None:
    dataframe = pd.DataFrame({"temp": [1, 2, 3], "atemp": [2, 4, 6], "hum": [3, 2, 1],
                              "windspeed": [1, 3, 2], "cnt": [10, 20, 30]})
    original = dataframe.copy(deep=True)
    pearson, spearman, counts = summarize_correlation_matrices(dataframe)
    pd.testing.assert_frame_equal(pearson, pearson.T)
    pd.testing.assert_frame_equal(spearman, spearman.T)
    assert pearson.loc["temp", "cnt"] == pytest.approx(1.0)
    assert spearman.loc["temp", "atemp"] == pytest.approx(1.0)
    assert counts.loc["temp", "cnt"] == 3
    assert not {"casual", "registered"} & set(pearson.columns)
    pd.testing.assert_frame_equal(dataframe, original)


def test_correlation_matrix_constant_column_stays_nan() -> None:
    dataframe = pd.DataFrame({"x": [1, 1, 1], "cnt": [1, 2, 3]})
    pearson, spearman, counts = summarize_correlation_matrices(dataframe, ("x", "cnt"))
    assert pd.isna(pearson.loc["x", "x"])
    assert pd.isna(spearman.loc["x", "cnt"])
    assert counts.loc["x", "cnt"] == 3


def test_reporting_inventory_and_evidence_use_real_outputs() -> None:
    result = validate_eda_outputs()
    assert len(result["figures"]) == 12
    assert len(result["tables"]) == 19
    assert set(result["counts"].values()) == {10437}
    evidence = collect_eda_evidence()
    assert len(evidence) == 12
    assert len({row["figure_id"] for row in evidence}) == 12


def test_observations_preserve_student_text_and_mark_changed_evidence(tmp_path) -> None:
    path = tmp_path / "observations.csv"
    evidence = [{"figure_id": f"{i:02d}", "figure_name": "x", "source_tables": "x.csv",
                 "calculated_evidence": "old"} for i in range(1, 13)]
    first = build_eda_observations(path, evidence, "a", "b", 10)
    first.loc[0, "student_observation"] = "Nhận định của nhóm"
    first.loc[0, "review_status"] = "approved"
    first.to_csv(path, index=False)
    evidence[0]["calculated_evidence"] = "new"
    second = build_eda_observations(path, evidence, "a", "b", 10)
    assert second.loc[0, "student_observation"] == "Nhận định của nhóm"
    assert second.loc[0, "review_status"] == "pending_student_review_evidence_changed"
    assert list(second.columns) == OBSERVATION_COLUMNS


def test_feature_evidence_preserves_student_decision(tmp_path) -> None:
    path = tmp_path / "features.csv"
    evidence = collect_eda_evidence()
    first = build_feature_evidence(path, evidence)
    first.loc[0, "student_decision"] = "Nhóm sẽ đánh giá"
    first.to_csv(path, index=False)
    second = build_feature_evidence(path, evidence)
    assert second.loc[0, "student_decision"] == "Nhóm sẽ đánh giá"
    assert list(second.columns) == FEATURE_COLUMNS
    excluded = second.set_index("candidate_feature")
    assert excluded.loc["casual", "proposed_action"] == "exclude"
    assert excluded.loc["registered", "leakage_risk"] == "critical"

