from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bikeflow_app.exceptions import ArtifactError
from bikeflow_app.services.model_evaluation_service import ModelEvaluationService


ROOT = Path(__file__).resolve().parents[1]


def test_model_evaluation_allowlist_excludes_row_level_and_restricted_sources():
    service = ModelEvaluationService(ROOT)
    paths = [entry["relative_path"].lower() for entry in service.sources.values()]
    forbidden = (
        "daily_demand.csv", "oof_predictions", "test_predictions", "residual_analysis_records",
        "residual_analysis_observations", "grouped_error_analysis_records", "grouped_error_analysis_observations",
        "top20", "largest_errors", "actual_targets", "frozen_predictions",
    )
    assert all(not any(token in path for token in forbidden) for path in paths)
    assert all(path.startswith("outputs/") for path in paths)
    assert all(entry["scope"] for entry in service.sources.values())


def test_approved_aggregate_sources_load_with_manifest_pinned_checksums():
    service = ModelEvaluationService(ROOT)
    metrics = service.read("final_test_metrics")
    importance = service.read("feature_family")
    assert {"method_id", "prediction_type", "evaluation_scope", "mae", "rmse", "r2"}.issubset(metrics.columns)
    assert set(metrics["evaluation_scope"]) == {"observed_test_rows"}
    assert set(importance["feature_family"]) == {"Temporal", "Calendar and day type", "Environmental"}
    assert all(event["authorization_decision"] == "ALLOW" for event in service.audit)
    assert all(event["checksum_verified"] for event in service.audit)


def test_unknown_source_and_scope_mismatch_are_denied_before_content_io():
    service = ModelEvaluationService(ROOT)
    with pytest.raises(ArtifactError):
        service.read("not_registered")
    assert service.audit[-1]["content_io_attempted"] is False
    with pytest.raises(ArtifactError):
        service.read("baseline_metrics", scope="application:data_analytics")
    assert service.audit[-1]["authorization_decision"] == "DENY"
    assert service.audit[-1]["content_io_attempted"] is False


def test_checksum_mismatch_stops_before_csv_parser(monkeypatch):
    service = ModelEvaluationService(ROOT)
    service.sources["baseline_metrics"]["expected_sha256"] = "0" * 64
    parser_calls = []
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: parser_calls.append(args))
    with pytest.raises(ArtifactError, match="SHA-256"):
        service.read("baseline_metrics")
    assert parser_calls == []
    assert service.audit[-1]["checksum_verified"] is False


def test_missing_approved_source_and_invalid_json_fail_closed(tmp_path):
    service = ModelEvaluationService(ROOT)
    service.sources["selection_decision"]["relative_path"] = "outputs/.pytest_tmp_codex/missing.json"
    with pytest.raises(ArtifactError, match="không tồn tại|không hợp lệ"):
        service.read("selection_decision")
    assert service.audit[-1]["content_io_attempted"] is False

    invalid = tmp_path / "bad.json"
    invalid.write_text('{"invalid": NaN}', encoding="utf-8")
    relative = invalid.resolve().relative_to(ROOT.resolve()).as_posix()
    import hashlib

    service.sources["selection_decision"]["relative_path"] = relative
    service.sources["selection_decision"]["expected_sha256"] = hashlib.sha256(invalid.read_bytes()).hexdigest()
    with pytest.raises(ArtifactError, match="strict JSON|hợp lệ"):
        service.read("selection_decision")
    assert service.audit[-1]["checksum_verified"] is True


def test_final_test_negative_r2_and_distinct_schema_stages_are_preserved():
    service = ModelEvaluationService(ROOT)
    metrics = service.read("final_test_metrics")
    lock = service.read("configuration_lock")
    parent_importance = service.read("parent_importance")
    transformed_importance = service.read("transformed_importance")
    assert (metrics["r2"] < 0).any()
    assert len(lock["raw_feature_schema"]) == 11
    assert len(lock["raw_feature_schema"]) + len(lock["engineered_feature_schema"]) == 18
    assert len(parent_importance) == 18
    assert len(transformed_importance) == 114
    assert lock["selected_method_id"] == "random_forest_reference"


def test_accepted_figure_bytes_are_read_only_and_checksum_verified():
    service = ModelEvaluationService(ROOT)
    content = service.read("figure_final_mae")
    assert content.startswith(b"\x89PNG\r\n\x1a\n")
    assert service.audit[-1]["checksum_verified"] is True


def test_gradient_boosting_cv_and_tuning_summaries_keep_execution_counts_distinct():
    service = ModelEvaluationService(ROOT)
    cv = service.read("gb_cv_method_comparison")
    ranking = service.read("gb_tuning_ranking")
    report = service.read("gb_tuning_report")
    assert len(ranking) == report["search_space"]["candidate_count"] == 30
    assert report["actual_execution_summary"]["logical_evaluations"] == 150
    assert report["actual_execution_summary"]["successful_tuning_research_fits_total"] == 145
    assert report["actual_execution_summary"]["successful_tuning_research_predicts_total"] == 145
    assert report["actual_execution_summary"]["reference_checkpoint_reuses"] == 5
    assert "mean_fold_mae" in cv.columns
    assert set(cv["scope"].str.contains("outer-train temporal CV")) == {True}
    assert all(event["checksum_verified"] for event in service.audit)


def test_step6_initial_model_metrics_are_aggregate_and_academic_review_stays_pending():
    service = ModelEvaluationService(ROOT)
    metrics = service.read("initial_model_metrics")
    report = service.read("initial_model_report")
    assert len(metrics) == 12
    assert {"method", "split", "n_samples", "mae", "rmse", "r2"}.issubset(metrics.columns)
    assert set(metrics["split"]) == {"train", "validation"}
    assert report["initial_comparison_completed"] is True
    assert any(row.get("academic_acceptance_status") == "PENDING" for row in report["readiness"])
    assert all(event["checksum_verified"] for event in service.audit)


def test_model_evaluation_page_renders_eight_tabs_and_approved_summaries():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(ROOT / "app.py", default_timeout=120).run()
    app.button[3].click().run()
    assert not app.exception
    assert len(app.tabs) == 8
    assert len(app.selectbox) >= 5
    assert len(app.get("plotly_chart")) >= 5
    assert len(app.get("image")) >= 5
    assert len(app.dataframe) >= 8
    assert any("R²" in str(metric.label) for metric in app.metric)


def test_model_evaluation_route_is_preserved_in_seven_page_registry():
    from bikeflow_app.ui.page_registry import get_page_definitions, validate_page_registry

    pages = get_page_definitions()
    validate_page_registry(pages)
    assert len(pages) == 5
    assert sum(page.page_id == "model-evaluation" for page in pages) == 1
    assert pages[3].render.__module__ == "bikeflow_app.ui.model_evaluation_view"
