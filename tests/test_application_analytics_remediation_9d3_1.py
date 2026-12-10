"""Synthetic access-control and no-I/O-on-deny regression tests."""

from pathlib import Path

import pytest

import bikeflow_app.services.analytics_service as analytics
from bikeflow_app.exceptions import ArtifactError
from bikeflow_app.services.analytics_service import (
    ANALYTICS_ACCESS_SCOPE,
    EXCLUDED_DAILY_TABLE,
    AnalyticsArtifactService,
    load_analytics_data,
)


ROOT = Path(__file__).resolve().parents[1]


def test_restricted_and_unknown_ids_are_denied_before_hash_or_csv_parser(monkeypatch):
    service = AnalyticsArtifactService(ROOT)
    hash_calls = []
    csv_calls = []
    monkeypatch.setattr(analytics, "_sha256", lambda path: hash_calls.append(path))
    original_read_csv = analytics.pd.read_csv

    def read_csv_spy(*args, **kwargs):
        csv_calls.append(args[0])
        return original_read_csv(*args, **kwargs)

    monkeypatch.setattr(analytics.pd, "read_csv", read_csv_spy)
    for denied_id in ("daily_demand", "unregistered_source"):
        with pytest.raises(ArtifactError, match="trước content I/O"):
            service.read_csv(denied_id)
    assert hash_calls == []
    assert csv_calls == []
    denied = [event for event in service.access_audit if event["authorization_decision"] == "DENY"]
    assert [event["artifact_id"] for event in denied] == ["daily_demand", "unregistered_source"]
    assert all(event["content_io_attempted"] is False and event["content_io_completed"] is False for event in denied)
    assert all(event["verification_result"] == "NOT_RUN" for event in denied)
    assert EXCLUDED_DAILY_TABLE not in {entry["relative_path"] for entry in service.entries.values()}


@pytest.mark.parametrize("operation", ["hash", "preview", "schema_probe", "cache_get", "read_pickle", "read_csv"])
def test_invalid_operation_or_scope_is_rejected_without_source_io(operation, monkeypatch):
    service = AnalyticsArtifactService(ROOT)
    hash_calls = []
    monkeypatch.setattr(analytics, "_sha256", lambda path: hash_calls.append(path))
    scope = "application:untrusted" if operation == "read_csv" else ANALYTICS_ACCESS_SCOPE
    with pytest.raises(ArtifactError):
        service.authorize_access("target_statistics", operation, scope=scope)
    assert hash_calls == []
    event = service.access_audit[-1]
    assert event["authorization_decision"] == "DENY"
    assert event["content_io_attempted"] is False
    assert event["content_io_completed"] is False


def test_contract_path_mismatch_is_denied_before_hashing(monkeypatch):
    service = AnalyticsArtifactService(ROOT)
    service.entries["target_statistics"]["relative_path"] = "outputs/../data/raw/forbidden.csv"
    hash_calls = []
    monkeypatch.setattr(analytics, "_sha256", lambda path: hash_calls.append(path))
    with pytest.raises(ArtifactError, match="trước content I/O"):
        service.read_csv("target_statistics")
    assert hash_calls == []
    assert service.access_audit[-1]["content_io_attempted"] is False


def test_path_resolution_rejects_synthetic_symlink_escape(monkeypatch, tmp_path):
    service = AnalyticsArtifactService(ROOT)
    # Use a synthetic path outside the workspace; pytest basetemp is inside it.
    outside = Path('Z:/synthetic-outside-workspace/outside.csv')
    original_resolve = Path.resolve

    def resolve_spy(path, *args, **kwargs):
        if path.name == "escape.csv":
            return outside
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve_spy)
    with pytest.raises(ArtifactError, match="workspace"):
        service._safe_path("outputs/application/escape.csv")


def test_authorized_summary_access_is_audited_before_hash_and_parse(monkeypatch):
    service = AnalyticsArtifactService(ROOT)
    events_seen_at_hash = []
    parser_events = []
    original_hash = analytics._sha256
    original_read_csv = analytics.pd.read_csv

    def hash_spy(path):
        events_seen_at_hash.append(service.access_audit[-1].copy())
        return original_hash(path)

    def read_csv_spy(path, *args, **kwargs):
        parser_events.append(service.access_audit[-1].copy())
        return original_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(analytics, "_sha256", hash_spy)
    monkeypatch.setattr(analytics.pd, "read_csv", read_csv_spy)
    frame = service.read_csv("target_statistics")
    assert len(frame) == 1
    assert events_seen_at_hash and events_seen_at_hash[-1]["authorization_decision"] == "ALLOW"
    assert events_seen_at_hash[-1]["content_io_attempted"] is True
    assert parser_events and parser_events[-1]["requested_operation"] == "read_csv"
    assert service.access_audit[-1]["authorization_decision"] == "AUTHORIZED_READ_COMPLETED"
    assert service.access_audit[-1]["content_io_completed"] is True
    assert service.access_audit[-1]["verification_result"] == "PASS_SHA256_AND_PARSE"


def test_authorized_figure_access_is_audited_and_decodes_only_allowlisted_png():
    service = AnalyticsArtifactService(ROOT)
    content, metadata = service.read_figure("figure_01")
    assert content[:8] == b"\x89PNG\r\n\x1a\n"
    assert metadata["kind"] == "png"
    assert service.access_audit[-1]["artifact_classification"] == "approved_eda_figure"
    assert service.access_audit[-1]["authorization_decision"] == "AUTHORIZED_READ_COMPLETED"
    assert service.access_audit[-1]["content_io_completed"] is True


def test_current_analytics_load_audits_only_explicit_allowlist_and_no_daily_id():
    data = load_analytics_data(ROOT)
    assert data["verification_count"] == 36
    assert data["figure_read_count"] == 12
    assert len(data["access_audit"]) == 38  # 2 fixed policy bootstrap reads + 36 approved artifacts
    assert all(event["authorization_decision"] in {"AUTHORIZED_BOOTSTRAP_READ_COMPLETED", "AUTHORIZED_READ_COMPLETED"} for event in data["access_audit"])
    assert not any(event["artifact_id"] == "daily_demand" for event in data["access_audit"])
    assert not any(event["relative_path"] == EXCLUDED_DAILY_TABLE for event in data["provenance"].values())


def test_current_analytics_source_keeps_denied_artifacts_out_of_fallback_paths():
    source = Path("bikeflow_app/services/analytics_service.py").read_text(encoding="utf-8")
    view = Path("bikeflow_app/ui/analytics_view.py").read_text(encoding="utf-8")
    assert EXCLUDED_DAILY_TABLE not in set(analytics.ALLOWED_SOURCE_PATHS.values())
    assert "read_csv(EXCLUDED_DAILY_TABLE" not in source
    assert "joblib.load(" not in source + view
    assert ".predict(" not in source + view
    assert "pd.read_csv(" in source  # only reachable after _verified_path authorization


def test_streamlit_analytics_render_and_all_prior_app_pages_remain_available():
    from streamlit.testing.v1 import AppTest

    def render_analytics():
        from bikeflow_app.pages.data_analytics import render

        render()

    app = AppTest.from_function(render_analytics, default_timeout=60).run()
    assert not app.exception
    assert len(app.tabs) == 6
    assert len(app.get("plotly_chart")) == 7
    assert any(len(box.options) == 12 for box in app.selectbox)

