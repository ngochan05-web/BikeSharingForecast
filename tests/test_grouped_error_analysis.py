import json

import numpy as np
import pandas as pd
import pytest

from src.grouped_error_analysis import (
    GroupedAnalysisError,
    add_analysis_groups,
    attach_metadata,
    daily_monthly_coverage,
    derive_calendar_features,
    grouped_error_metrics,
    load_scoped_metadata,
    normalized_environment_bins,
    validate_expected_identities,
    validate_metadata,
    validate_metadata_authorization,
    validate_records,
)


METHODS = ("global_mean", "hourly_mean", "hour_workingday_mean", "random_forest_reference")


def fixture_frames():
    rows = []
    for i, ts in enumerate(pd.date_range("2012-08-08", periods=3, freq="h")):
        for method_i, method in enumerate(METHODS):
            actual = float(10 + i)
            raw = float(8 + i + method_i)
            clipped = max(raw, 0.0)
            residual = actual - clipped
            rows.append({"method_id": method, "row_identifier": 13916 + i, "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                         "forecast_origin": ts.normalize().strftime("%Y-%m-%d %H:%M:%S"), "forecast_hour_index": i,
                         "actual": actual, "raw_prediction": raw, "clipped_prediction": clipped,
                         "residual": residual, "absolute_error": abs(residual), "squared_error": residual**2})
    records = pd.DataFrame(rows)
    metadata = pd.DataFrame({"row_identifier": [13916, 13917, 13918], "timestamp": pd.date_range("2012-08-08", periods=3, freq="h"),
                             "season": [3, 3, 3], "mnth": [8, 8, 8], "hr": [0, 1, 2], "holiday": [0, 0, 0],
                             "weekday": [3, 3, 3], "workingday": [1, 1, 1], "weathersit": [1, 1, 2],
                             "temp": [.5, .6, .7], "atemp": [.5, .6, .7], "hum": [.4, .5, .6], "windspeed": [.1, .2, .3]})
    return records, metadata


def test_record_and_metadata_contract_accepts_synthetic_rows():
    records, metadata = fixture_frames()
    validate_records(records)
    validate_metadata(metadata)
    validate_expected_identities(records[["row_identifier", "timestamp"]].drop_duplicates())


@pytest.mark.parametrize("bad", [pd.DataFrame({"row_identifier": [1], "timestamp": ["bad"]}),
                                   pd.DataFrame({"row_identifier": [1, 1], "timestamp": ["2012-01-01", "2012-01-01"]})])
def test_expected_identities_reject_invalid_or_duplicate_rows(bad):
    with pytest.raises(GroupedAnalysisError):
        validate_expected_identities(bad)


def test_metadata_rejects_targets_and_missing_columns():
    _, metadata = fixture_frames()
    with pytest.raises(GroupedAnalysisError, match="forbidden"):
        validate_metadata(metadata.assign(cnt=1))
    with pytest.raises(GroupedAnalysisError, match="Missing"):
        validate_metadata(metadata.drop(columns="temp"))


def test_metadata_authorization_fails_closed_on_wrong_scope():
    auth = {"authorization_status": "AUTHORIZED", "source_path": "data/raw/hour.csv"}
    with pytest.raises(GroupedAnalysisError):
        validate_metadata_authorization(auth)


def test_metadata_authorization_accepts_explicit_allowlist():
    auth = {"authorization_status": "AUTHORIZED", "source_path": "data/processed/hour_cleaned.csv",
            "columns": ["instant", "dteday", "season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"],
            "target_columns_accessed": False, "row_scope": "exact locked Final Test row_identifier + timestamp identities",
            "research_fit_authorized": False, "research_predict_authorized": False}
    validate_metadata_authorization(auth)


def test_attach_metadata_joins_by_identity_and_preserves_source():
    records, metadata = fixture_frames()
    before = records.copy(deep=True)
    joined = attach_metadata(records, metadata)
    pd.testing.assert_frame_equal(records, before)
    assert len(joined) == len(records)
    assert "weathersit" in joined and joined["actual"].tolist() == records["actual"].tolist()


def test_attach_metadata_rejects_misaligned_timestamp():
    records, metadata = fixture_frames()
    metadata.loc[0, "timestamp"] += pd.Timedelta(days=1)
    with pytest.raises(GroupedAnalysisError, match="missing metadata"):
        attach_metadata(records, metadata)


def test_calendar_groups_and_peak_windows_are_deterministic():
    records, _ = fixture_frames()
    before = records.copy(deep=True)
    calendar = derive_calendar_features(records.drop_duplicates("row_identifier"))
    assert calendar.hour.tolist() == [0, 1, 2]
    assert calendar.weekday.tolist() == [3, 3, 3]
    assert calendar.day_period.tolist() == ["night"] * 3
    grouped = add_analysis_groups(pd.DataFrame({"hour": [7, 10, 12, 17], "workingday": [1, 1, 0, 0]}))
    assert grouped.peak_group.tolist() == ["workingday_morning_peak", "workingday_other", "nonworking_peak", "nonworking_other"]
    pd.testing.assert_frame_equal(records, before)


def test_environment_bins_check_domain_without_clipping():
    result = normalized_environment_bins([0.0, .2, .4, .6, .8, 1.0])
    assert result.iloc[0] == "[0.0, 0.2)"
    assert result.iloc[-1] == "[0.8, 1.0]"
    with pytest.raises(GroupedAnalysisError):
        normalized_environment_bins([1.01])


def test_grouped_metrics_reconcile_row_counts_and_report_small_n():
    records, _ = fixture_frames()
    records["hour"] = records["forecast_hour_index"]
    result = grouped_error_metrics(records, "hour")
    assert len(result) == len(METHODS) * 3
    assert result.n.sum() == len(records)
    assert result.low_sample_size_warning.all()


def test_daily_monthly_coverage_never_imputes_missing_hours():
    records, _ = fixture_frames()
    daily, monthly = daily_monthly_coverage(records, test_start="2012-08-08", test_end="2012-08-08")
    rf_daily = daily.loc[daily.method_id.eq("random_forest_reference")].iloc[0]
    assert rf_daily.observed_hours == 3
    assert rf_daily.missing_hours == 21
    assert len(monthly) == len(METHODS)
    assert monthly.expected_hours.eq(24).all()
    assert monthly.missing_hours.eq(21).all()


def test_scoped_loader_uses_only_authorized_columns_and_identity_join(tmp_path, monkeypatch):
    records, metadata = fixture_frames()
    source = tmp_path / "source.csv"
    source_frame = metadata.rename(columns={"row_identifier": "instant", "timestamp": "timestamp"}).copy()
    source_frame["dteday"] = pd.to_datetime(source_frame.timestamp).dt.strftime("%Y-%m-%d")
    source_frame = source_frame.drop(columns="timestamp")
    source_frame.to_csv(source, index=False)
    # A small fixture file is supplied through the same repository-relative contract.
    (tmp_path / "data/processed").mkdir(parents=True)
    source.replace(tmp_path / "data/processed/hour_cleaned.csv")
    auth = {"authorization_status": "AUTHORIZED", "source_path": "data/processed/hour_cleaned.csv",
            "columns": ["instant", "dteday", "season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"],
            "target_columns_accessed": False, "row_scope": "exact locked Final Test row_identifier + timestamp identities",
            "research_fit_authorized": False, "research_predict_authorized": False}
    auth_path = tmp_path / "auth.json"
    auth_path.write_text(json.dumps(auth), encoding="utf-8")
    identities = records[["row_identifier", "timestamp"]].drop_duplicates()
    result, evidence = load_scoped_metadata(identities, auth_path, root=tmp_path, chunksize=2)
    assert len(result) == 3
    assert evidence["physical_rows_scanned"] == 3
    assert evidence["target_columns_materialized"] == 0


def test_import_and_default_entrypoint_do_not_access_research_data(monkeypatch):
    import src.grouped_error_analysis as module
    monkeypatch.setattr(module.pd, "read_csv", lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected read")))
    assert module.main([]) == 0
