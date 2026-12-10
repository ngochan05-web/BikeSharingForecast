from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

from bikeflow_app.ui.page_registry import get_page_definitions, validate_page_registry

ROOT = Path(__file__).resolve().parents[1]


def _json(relative_path: str):
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8-sig"))


def test_integration_registry_matches_runtime_routes_and_accepted_handoffs():
    registry = _json("outputs/application/integration/integration_page_registry.json")
    actual = get_page_definitions()
    validate_page_registry(actual)
    actual_ids = [page.page_id for page in actual]
    registry_ids = [page["page_id"] for page in registry["pages"]]
    assert actual_ids == registry_ids[:5]
    assert registry_ids[5:] == ["future-scenarios", "bike-operations"]
    assert len(registry_ids) == 7 and len(set(registry_ids)) == 7
    assert [page["integration_status"] for page in registry["pages"][:3]] == [
        "INTEGRATED_ACCEPTED", "INTEGRATED_ACCEPTED", "INTEGRATED_ACCEPTED_WITH_DOCUMENTED_EXCEPTION"
    ]
    assert all(page["integration_status"] == "SHELL_ONLY_NOT_IN_SCOPE_OF_9D4" for page in registry["pages"][3:])
    assert _json("outputs/application/dashboard/step9d2_handoff.json")["dashboard_technical_acceptance"] is True
    assert _json("outputs/application/dataset/step9d3_handoff.json")["dataset_technical_acceptance"] is True
    handoff = _json("outputs/application/analytics/remediation/9d3_3/step9d4_final_handoff.json")
    assert handoff["data_analytics_final_technical_acceptance"] is True
    assert handoff["data_analytics_acceptance_with_documented_exception"] is True


def test_integrated_navigation_sequences_keep_all_pages_reachable():
    from streamlit.testing.v1 import AppTest

    pages = get_page_definitions()
    routes = {page.page_id: page for page in pages}
    app = AppTest.from_file(ROOT / "app.py", default_timeout=30).run()
    sequences = [
        ["dashboard", "dataset", "data-analytics", "dashboard"],
        ["dataset", "dashboard", "data-analytics", "dataset"],
        ["data-analytics", "model-evaluation", "dashboard"],
        ["demand-prediction", "dashboard"],
    ]
    for sequence in sequences:
        for page_id in sequence:
            page = routes[page_id]
            button = next(item for item in app.button if item.label == page.navigation_label)
            button.click().run()
            assert not app.exception
            rendered_title = "Tổng quan hệ thống" if page_id == "dashboard" else page.title
            if page_id != "demand-prediction":
                assert rendered_title in [item.value for item in app.title]
            else:
                assert app.title or app.header or app.subheader


def test_dashboard_dataset_split_counts_and_train_eda_scope_are_consistent():
    dashboard = _json("outputs/application/dashboard/dashboard_report.json")
    dataset = _json("outputs/application/dataset/dataset_report.json")
    analytics = _json("outputs/application/analytics/analytics_report.json")
    analytics_validation = _json("outputs/application/analytics/analytics_data_validation_report.json")
    dashboard_splits = dashboard["splits"]
    dataset_splits = dataset["temporal_split"]["splits"]
    assert [x["name"] for x in dashboard_splits] == ["train", "validation", "test"]
    assert [x["row_count"] for x in dataset_splits] == [x["rows"] for x in dashboard_splits]
    assert [x["start_timestamp"] for x in dataset_splits] == [x["start"] for x in dashboard_splits]
    assert [x["end_timestamp"] for x in dataset_splits] == [x["end"] for x in dashboard_splits]
    assert sum(x["rows"] for x in dashboard_splits) == dataset["data_sources"]["rows"]
    assert dashboard["dataset"]["rows"] == dataset["data_sources"]["rows"]
    assert analytics_validation["scope"]["name"] == "outer_train"
    assert analytics["scope"]["rows"] == dashboard_splits[0]["rows"] == dataset_splits[0]["row_count"]
    assert analytics["scope"]["start"] == dashboard_splits[0]["start"]
    assert analytics["scope"]["end"] == dashboard_splits[0]["end"]
    assert "17379/17389" in " ".join(dataset["known_limitations"])


def test_dashboard_final_test_metrics_match_saved_canonical_metric_artifact():
    dashboard = _json("outputs/application/dashboard/dashboard_report.json")
    contract = _json("outputs/application/dashboard/dashboard_data_contract.json")
    source = contract["sources"]["test_metrics"]
    path = ROOT / source["relative_path"]
    assert path.is_file()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == source["sha256"]
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    canonical = {row["method_id"]: row for row in rows if row["evaluation_scope"] == "observed_test_rows"}
    displayed = {row["method_id"]: row for row in dashboard["final_test_metrics"]}
    assert set(displayed) == set(canonical)
    assert len(displayed) == 4
    for method_id, row in displayed.items():
        source_row = canonical[method_id]
        assert row["n_samples"] == int(source_row["n_samples"]) == 3464
        for metric in ("mae", "rmse", "r2"):
            assert math.isclose(row[metric], float(source_row[metric]), rel_tol=0, abs_tol=1e-12)
        assert row["scope"] == "observed_test_rows"
    model = dashboard["model"]
    assert model["method_id"] == "random_forest_reference"
    assert model["current_runtime_loaded"] is False and model["prediction_authorized"] is False


def test_final_and_historical_feature_schemas_remain_distinct_across_pages():
    dashboard = _json("outputs/application/dashboard/dashboard_report.json")
    dataset = _json("outputs/application/dataset/dataset_report.json")
    analytics = _json("outputs/application/analytics/analytics_report.json")
    model = dashboard["model"]
    schema = analytics["schema"]
    assert model["raw_feature_count"] == dataset["feature_schema"]["raw"] == len(schema["raw_features"]) == 11
    assert model["parent_feature_count"] == dataset["feature_schema"]["parent"] == len(schema["parent_features"]) == 18
    assert model["transformed_feature_count"] == dataset["feature_schema"]["transformed"] == schema["transformed_feature_count"] == 114
    assert dataset["feature_schema"]["historical_step5_parent"] == schema["historical_parent_count"] == 20
    assert {"is_rush_hour", "is_nonworking_peak"}.issubset(set(schema["historical_features"]))
    assert not {"is_rush_hour", "is_nonworking_peak"}.intersection(schema["parent_features"])


def test_historical_analytics_fail_and_documented_exception_are_both_preserved():
    original = _json("outputs/application/analytics/analytics_report.json")
    original_handoff = _json("outputs/application/analytics/step9d4_handoff.json")
    closure = _json("outputs/application/analytics/remediation/9d3_3/incident_closure_report.json")
    final_handoff = _json("outputs/application/analytics/remediation/9d3_3/step9d4_final_handoff.json")
    assert original["status"] == "NOT_TECHNICALLY_ACCEPTED"
    assert original["acceptance_checks"]["FAIL"] == original["acceptance_checks"]["blocking_fail"] == 1
    assert original_handoff["data_analytics_technical_acceptance"] is False
    assert original_handoff["ready_for_dashboard_dataset_analytics_integration_acceptance"] is False
    assert closure["closure_status"] == "CLOSED_WITH_DOCUMENTED_EXCEPTION"
    assert closure["historical_execution_compliance_passed"] is False
    assert closure["historical_ANA47_status"] == "FAIL_PRESERVED"
    assert final_handoff["historical_blocking_fail_preserved"] is True
    assert final_handoff["exact_immediate_pre_patch_snapshot_available"] is False
    assert final_handoff["exact_patch_byte_scope_verified"] is False
    assert final_handoff["actual_model_loading_authorized"] is False
    assert final_handoff["actual_demo_prediction_authorized"] is False
    assert final_handoff["research_dataset_access_authorized"] is False
    assert final_handoff["academic_acceptance"] is False
    assert final_handoff["operational_readiness"] is False
