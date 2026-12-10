"""Regression coverage for the read-only Step 9D.3 analytics page."""

import json
from pathlib import Path

import pytest

from bikeflow_app.exceptions import ArtifactError
from bikeflow_app.services.analytics_service import (
    ALLOWED_SOURCE_PATHS,
    EXCLUDED_DAILY_TABLE,
    AnalyticsArtifactService,
    load_analytics_data,
)


ROOT = Path(__file__).resolve().parents[1]


def test_accepted_eda_aggregates_and_saved_figures_load_from_pinned_sources():
    data = load_analytics_data(ROOT)
    assert data["verification_count"] == 36
    assert data["figure_read_count"] == 12
    assert len(data["tables"]) == 18
    assert len(data["observations"]) == 12
    assert len(data["feature_evidence"]) == 24
    assert len(data["figures"]) == 12
    assert int(data["scope"]["scope_row_count"]) == int(data["report"]["data_scope"]["train_rows"])


def test_daily_per_date_table_is_excluded_from_content_allowlist():
    assert EXCLUDED_DAILY_TABLE not in set(ALLOWED_SOURCE_PATHS.values())
    data = load_analytics_data(ROOT)
    assert data["excluded_daily_aggregate"]["relative_path"] == EXCLUDED_DAILY_TABLE
    assert all(item["relative_path"] != EXCLUDED_DAILY_TABLE for item in data["provenance"].values())


def test_final_and_historical_feature_schema_are_kept_distinct_and_verified():
    schema = load_analytics_data(ROOT)["model_schema"]
    assert len(schema["raw_features"]) == 11
    assert len(schema["derived_features"]) == 7
    assert len(schema["parent_features"]) == 18
    assert schema["transformed_feature_count"] == 114
    assert schema["historical_parent_count"] == 20
    assert "is_rush_hour" in schema["historical_features"]
    assert "is_rush_hour" in schema["excluded_from_final"]


def test_saved_summary_values_and_rare_weather_group_are_preserved():
    data = load_analytics_data(ROOT)
    target = data["tables"]["target_statistics"].iloc[0]
    weather = data["tables"]["weather_demand"]
    assert target["count"] == 10437
    assert target["mean"] == pytest.approx(145.01207243460766)
    assert int(weather.loc[weather["group"] == 4, "count"].iloc[0]) == 3


def test_weekday_codes_and_saved_correlation_matrices_are_valid():
    data = load_analytics_data(ROOT)
    assert list(data["tables"]["hour_weekday_mean"]["weekday"]) == list(range(7))
    assert list(data["correlations"]["pearson"].index) == ["temp", "atemp", "hum", "windspeed", "cnt"]
    assert data["correlations"]["pair_counts"].to_numpy().min() == 10437


def test_student_owned_observation_and_decision_fields_remain_unapproved():
    data = load_analytics_data(ROOT)
    assert "student_observation" in data["observations"]
    assert "student_decision" in data["feature_evidence"]
    assert data["student_review"]["observations_approved"] == 0
    assert data["student_review"]["feature_decisions_pending"] == 24


def test_artifact_service_rejects_traversal_and_data_directory_access():
    service = AnalyticsArtifactService(ROOT)
    with pytest.raises(ArtifactError):
        service._safe_path("outputs/../data/raw/hour.csv")
    with pytest.raises(ArtifactError):
        service._safe_path("data/processed/hour_cleaned.csv")


def test_artifact_service_rejects_non_allowlisted_ids_and_modified_digest():
    service = AnalyticsArtifactService(ROOT)
    with pytest.raises(ArtifactError, match="không thuộc allowlist"):
        service.read_csv("daily_demand")
    service.entries["target_statistics"]["sha256"] = "0" * 64
    with pytest.raises(ArtifactError, match="SHA không khớp protected snapshot"):
        service.read_csv("target_statistics")


def test_png_dimensions_are_checked_against_accepted_report():
    service = AnalyticsArtifactService(ROOT)
    service.entries["figure_01"]["figure_metadata"]["width"] += 1
    with pytest.raises(ArtifactError, match="dimensions không khớp report"):
        service.read_figure("figure_01")


def test_analytics_page_renders_saved_content_without_model_or_dataset_execution():
    from streamlit.testing.v1 import AppTest

    def render_analytics_page():
        from bikeflow_app.pages.data_analytics import render

        render()

    app = AppTest.from_function(render_analytics_page, default_timeout=60).run()
    assert not app.exception
    assert len(app.tabs) == 6
    assert len(app.metric) >= 6
    assert len(app.dataframe) >= 8
    assert len(app.get("plotly_chart")) == 7
    assert len(app.get("image")) >= 10
    assert any(len(box.options) == 12 for box in app.selectbox)
    assert any("Train observations" in str(metric.label) for metric in app.metric)


def test_analytics_runtime_modules_have_no_execution_or_dataset_access_path():
    sources = [
        Path("bikeflow_app/services/analytics_service.py").read_text(encoding="utf-8"),
        Path("bikeflow_app/ui/analytics_view.py").read_text(encoding="utf-8"),
    ]
    forbidden = ["joblib.load(", ".predict(", ".fit(", ".fit_transform(", ".partial_fit(", "read_csv(EXCLUDED_DAILY_TABLE", "data/raw/", "data/processed/"]
    assert all(token not in source for source in sources for token in forbidden)


def test_analytics_contract_is_strict_json_and_pins_only_allowlisted_content_sources():
    contract = json.loads(Path("outputs/application/analytics/analytics_data_contract.json").read_text(encoding="utf-8"))
    assert set(contract["sources"]) == set(ALLOWED_SOURCE_PATHS)
    assert all(source["access_mode"] == "content" for source in contract["sources"].values())
    assert EXCLUDED_DAILY_TABLE in {item["relative_path"] for item in contract["excluded_sources"]}
