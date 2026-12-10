"""Synthetic security checks and read-only Dashboard integration tests for 9D.1."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from bikeflow_app.exceptions import ArtifactError
from bikeflow_app.ui.dashboard_view import build_feature_family_figure, build_test_comparison_figure
from bikeflow_app.services.dashboard_service import (
    ALLOWED_IDS,
    CONTRACT_PATH,
    SNAPSHOT_PATH,
    DashboardArtifactService,
    load_dashboard_data,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _synthetic_contract(root: Path) -> Path:
    original = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    sources = {}
    snapshot_entries = []
    for artifact_id in sorted(ALLOWED_IDS):
        template = original["sources"][artifact_id]
        path = root / template["relative_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if template["format"] == "json":
            path.write_text('{"synthetic": true}', encoding="utf-8")
        else:
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(template["columns"])
        digest = _sha(path)
        entry = dict(template, size_bytes=path.stat().st_size, sha256=digest)
        sources[artifact_id] = entry
        snapshot_entries.append({"path": template["relative_path"], "size_bytes": path.stat().st_size, "sha256": digest})
    snapshot_path = root / SNAPSHOT_PATH
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(json.dumps({"files": snapshot_entries, "new_path_checksums": []}), encoding="utf-8")
    contract = dict(original, snapshot_sha256=_sha(snapshot_path), sources=sources)
    contract_path = root / "synthetic_dashboard_contract.json"
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    return contract_path


def test_dashboard_loads_only_verified_accepted_summaries():
    data = load_dashboard_data(Path.cwd())
    assert data["artifact_reads"] == len(ALLOWED_IDS)
    assert [item["name"] for item in data["splits"]] == ["train", "validation", "test"]
    assert {item["scope"] for item in data["metrics"]} == {"observed_test_rows"}
    assert {item["method_id"] for item in data["metrics"]} == {
        "global_mean", "hourly_mean", "hour_workingday_mean", "random_forest_reference"
    }
    assert data["model"]["current_runtime_loaded"] is False
    assert data["model"]["prediction_authorized"] is False
    assert data["demo"]["ground_truth_available"] is False
    assert data["demo"]["accuracy_metrics_computed"] is False


def test_dashboard_contract_uses_exact_allowlist_and_schema(tmp_path):
    contract = _synthetic_contract(tmp_path)
    service = DashboardArtifactService(tmp_path, contract)
    assert service.read_json("data_quality")["synthetic"] is True
    assert list(service.read_csv("split").columns) == service.entries["split"]["columns"]
    assert service.read_count == 2


def test_dashboard_detects_changed_source_digest(tmp_path):
    contract = _synthetic_contract(tmp_path)
    service = DashboardArtifactService(tmp_path, contract)
    source = tmp_path / service.entries["data_quality"]["relative_path"]
    source.write_text('{"synthetic": false}', encoding="utf-8")
    with pytest.raises(ArtifactError, match="Artifact summary"):
        service.read_json("data_quality")


def test_dashboard_rejects_path_traversal_and_dataset_paths(tmp_path):
    contract_path = _synthetic_contract(tmp_path)
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract["sources"]["data_quality"]["relative_path"] = "../../data/raw/hour.csv"
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    service = DashboardArtifactService(tmp_path, contract_path)
    with pytest.raises(ArtifactError, match="an toàn"):
        service.read_json("data_quality")


def test_dashboard_rejects_missing_or_extra_registry_ids(tmp_path):
    contract_path = _synthetic_contract(tmp_path)
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract["sources"].pop("demo_report")
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    with pytest.raises(ArtifactError, match="allowlist"):
        DashboardArtifactService(tmp_path, contract_path)


def test_dashboard_rejects_modified_historical_snapshot(tmp_path):
    contract_path = _synthetic_contract(tmp_path)
    snapshot = tmp_path / SNAPSHOT_PATH
    snapshot.write_text('{"files": [], "new_path_checksums": []}', encoding="utf-8")
    with pytest.raises(ArtifactError, match="digest"):
        DashboardArtifactService(tmp_path, contract_path)


def test_final_test_chart_uses_four_summary_methods_and_zero_origin():
    data = load_dashboard_data(Path.cwd())
    figure = build_test_comparison_figure(data["metrics"])
    assert list(figure.data[0].y) == [item["method"] for item in data["metrics"]]
    assert figure.layout.xaxis.rangemode == "tozero"
    assert len(figure.data[0].x) == 4


def test_feature_family_chart_uses_saved_mdi_summary():
    data = load_dashboard_data(Path.cwd())
    figure = build_feature_family_figure(data["feature_families"])
    assert list(figure.data[0].x) == [row["importance_percent"] for row in data["feature_families"]]
    assert len(figure.data[0].y) == 3


def test_dashboard_page_renders_without_loading_model_or_predicting():
    from streamlit.testing.v1 import AppTest

    def render_dashboard():
        from bikeflow_app.pages.dashboard import render
        render()

    app = AppTest.from_function(render_dashboard, default_timeout=20).run()
    assert not app.exception
    assert any("MAE" in metric.label for metric in app.metric)
    assert any("Random Forest Reference" in str(item.value) for item in app.markdown)


def test_dashboard_data_labels_missing_hours_and_demo_scope_separately():
    data = load_dashboard_data(Path.cwd())
    assert data["dataset"]["missing_values"] == 0
    assert data["dataset"]["missing_hours"] > 0
    assert data["demo"]["assumption_label"]
    assert data["demo"]["daily"]["ground_truth_available"] is False
