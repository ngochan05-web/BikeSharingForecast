"""Regression tests for Dataset page summary integration and access boundaries."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from bikeflow_app.exceptions import ArtifactError
from bikeflow_app.services import dataset_service
from bikeflow_app.services.dataset_service import (
    ALLOWED_SOURCE_PATHS,
    CONTRACT_PATH,
    SNAPSHOT_PATH,
    DatasetArtifactService,
    filter_dictionary,
    load_dataset_data,
)


def _write_test_service(tmp_path: Path, monkeypatch, source_id: str, content: bytes) -> DatasetArtifactService:
    original_path = Path(CONTRACT_PATH)
    contract = json.loads(original_path.read_text(encoding="utf-8"))
    source = contract["sources"][source_id]
    digest = hashlib.sha256(content).hexdigest()
    source_path = tmp_path / source["relative_path"]
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_bytes(content)
    source["sha256"] = digest
    source["size_bytes"] = len(content)
    snapshot = {"files": [{"path": source["relative_path"], "sha256": digest, "size_bytes": len(content)}], "new_path_checksums": []}
    snapshot_path = tmp_path / SNAPSHOT_PATH
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_bytes = json.dumps(snapshot, separators=(",", ":")).encode("utf-8")
    snapshot_path.write_bytes(snapshot_bytes)
    contract["snapshot_sha256"] = hashlib.sha256(snapshot_bytes).hexdigest()
    contract_path = tmp_path / "dataset_test_contract.json"
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    monkeypatch.setattr(dataset_service, "PINNED_SNAPSHOT_SHA256", contract["snapshot_sha256"])
    return DatasetArtifactService(tmp_path, contract_path)


def test_dataset_summary_service_loads_only_verified_sources():
    data = load_dataset_data(Path.cwd())
    assert data["artifact_reads"] == len(ALLOWED_SOURCE_PATHS)
    assert data["dataset"]["rows"] == 17379
    assert data["dataset"]["raw_columns"] == 17
    assert data["dataset"]["cleaned_columns"] == 18
    assert data["dataset"]["missing_values"] == 0
    assert data["dataset"]["missing_hours"] == 165
    assert data["dataset"]["expected_hours"] == 17544
    assert sum(int(row["row_count"]) for row in data["splits"]) == data["dataset"]["rows"]


def test_dictionary_preserves_raw_target_excluded_metadata_and_timestamp_roles():
    rows = {row["Biến"]: row for row in load_dataset_data(Path.cwd())["dictionary"]}
    assert len(rows) == 18
    assert rows["season"]["Vai trò trong ứng dụng"] == "Đầu vào mô hình cuối"
    assert rows["cnt"]["Vai trò trong ứng dụng"] == "Biến mục tiêu"
    assert rows["casual"]["Vai trò trong ứng dụng"] == "Loại khỏi đầu vào — leakage trực tiếp"
    assert rows["yr"]["Vai trò trong ứng dụng"] == "Loại khỏi schema cuối"
    assert rows["instant"]["Vai trò trong ứng dụng"] == "Metadata / thứ tự thời gian"
    assert rows["timestamp"]["Provenance"].endswith("Bước 3")


def test_final_schema_is_separate_from_historical_step5_schema():
    data = load_dataset_data(Path.cwd())
    schema = data["model_schema"]
    assert schema["raw_count"] == 11
    assert schema["parent_count"] == 18
    assert schema["transformed_feature_count"] == 114
    assert schema["historical_parent_count"] == 20
    assert schema["derived_features"] == ["hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend", "day_period", "hour_workingday"]
    assert schema["historical_features"] == ["hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend", "is_rush_hour", "is_nonworking_peak", "day_period", "hour_workingday"]
    assert data["raw_input_fields"][0]["name"] == "season"
    assert len(data["raw_input_fields"]) == 11


def test_missing_values_are_distinct_from_missing_hour_timestamps():
    data = load_dataset_data(Path.cwd())
    checks = {row["Kiểm tra"]: row for row in data["quality_checks"]}
    assert checks["Missing values trong bản ghi"]["Số lượng"] == 0
    assert checks["Timestamp giờ bị thiếu tự nhiên"]["Số lượng"] == 165
    assert checks["Timestamp giờ bị thiếu tự nhiên"]["Trạng thái"] == "OBSERVED"
    assert data["temporal_distribution_by_year"] == [
        {"year": 2011, "missing_hour_count": 115},
        {"year": 2012, "missing_hour_count": 50},
    ]


def test_data_quality_keeps_unresolved_items_pending_and_reports_iqr_candidates():
    data = load_dataset_data(Path.cwd())
    assert any(row["Trạng thái"] == "PENDING" for row in data["quality_checks"])
    outliers = {row["column_name"]: row for row in data["outliers"]}
    assert outliers["cnt"]["outlier_count"] == 505
    assert outliers["temp"]["outlier_count"] == 0
    assert outliers["windspeed"]["outlier_count"] == 342


def test_cleaning_summary_preserves_rows_and_original_values():
    cleaning = load_dataset_data(Path.cwd())["cleaning_report"]
    assert cleaning["shape_before"] == [17379, 17]
    assert cleaning["shape_after"] == [17379, 18]
    assert cleaning["rows_added"] == 0
    assert cleaning["rows_removed"] == 0
    assert cleaning["values_modified"] == 0


def test_descriptive_statistics_are_loaded_with_full_dataset_scope():
    data = load_dataset_data(Path.cwd())
    assert len(data["descriptive_statistics"]) > 0
    assert data["provenance"]["descriptive_statistics"]["research_step"] == "Step 2"
    assert "Full observed dataset" in data["provenance"]["descriptive_statistics"]["statistical_scope"]


def test_dictionary_filters_operate_only_on_saved_summary_frame():
    frame = pd.DataFrame(load_dataset_data(Path.cwd())["dictionary"])
    result = filter_dictionary(frame, search="hour_sin", group="Tất cả", role="Tất cả")
    assert result.empty  # Derived features are documented separately from raw-column dictionary.
    raw = filter_dictionary(frame, search="nhiệt độ", group="Tất cả", role="Đầu vào mô hình cuối")
    assert set(raw["Biến"]) == {"temp", "atemp"}
    all_rows = filter_dictionary(frame)
    assert len(all_rows) == len(frame)


def test_source_metadata_comes_from_saved_document_and_has_no_http_client():
    data = load_dataset_data(Path.cwd())
    assert data["source_information"]["DOI bộ dữ liệu"] == "10.24432/C5W894"
    assert "Washington D.C." in data["source_information"]["Phạm vi"]
    module_source = Path("bikeflow_app/services/dataset_service.py").read_text(encoding="utf-8")
    assert "requests.get" not in module_source
    assert "urlopen(" not in module_source


def test_service_rejects_path_traversal_even_if_contract_is_edited(tmp_path, monkeypatch):
    content = b'{"overview":{}}'
    service = _write_test_service(tmp_path, monkeypatch, "quality_report", content)
    contract = json.loads(service.contract_path.read_text(encoding="utf-8"))
    contract["sources"]["quality_report"]["relative_path"] = "../../data/raw/hour.csv"
    contract["snapshot_sha256"] = service.contract["snapshot_sha256"]
    contract_path = tmp_path / "edited_contract.json"
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    with pytest.raises(ArtifactError, match="Đường dẫn nguồn không thuộc allowlist code"):
        DatasetArtifactService(tmp_path, contract_path)


def test_service_rejects_source_digest_that_is_not_in_protected_snapshot(tmp_path, monkeypatch):
    service = _write_test_service(tmp_path, monkeypatch, "quality_report", b'{"overview":{}}')
    service.entries["quality_report"]["sha256"] = "0" * 64
    with pytest.raises(ArtifactError, match="Checksum nguồn không khớp snapshot"):
        service.read_json("quality_report")


def test_service_rejects_bad_csv_schema_after_integrity_verification(tmp_path, monkeypatch):
    content = b"wrong,header\n1,2\n"
    service = _write_test_service(tmp_path, monkeypatch, "column_summary", content)
    with pytest.raises(ArtifactError, match="CSV schema không khớp contract"):
        service.read_csv("column_summary")


def test_service_rejects_nonfinite_numeric_summary(tmp_path, monkeypatch):
    contract = json.loads(Path(CONTRACT_PATH).read_text(encoding="utf-8"))
    columns = contract["sources"]["column_summary"]["columns"]
    values = {name: "1" for name in columns}
    values["column_name"] = "synthetic"
    values["data_type"] = "float64"
    values["missing_percentage"] = "inf"
    from io import StringIO

    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerow(values)
    service = _write_test_service(tmp_path, monkeypatch, "column_summary", buffer.getvalue().encode("utf-8"))
    with pytest.raises(ArtifactError, match="không hữu hạn"):
        service.read_csv("column_summary")


def test_dataset_page_renders_all_sections_without_model_or_dataset_execution():
    from streamlit.testing.v1 import AppTest

    def render_dataset_page():
        from bikeflow_app.pages.dataset import render

        render()

    app = AppTest.from_function(render_dataset_page, default_timeout=30).run()
    assert not app.exception
    assert len(app.metric) >= 5
    assert len(app.tabs) == 6
    assert len(app.dataframe) >= 6
    assert any("17.379" in str(metric.value) for metric in app.metric)


def test_dataset_module_has_no_model_loader_or_transform_calls():
    source = Path("bikeflow_app/services/dataset_service.py").read_text(encoding="utf-8")
    forbidden = ["joblib.load(", ".predict(", ".fit(", ".transform(", ".fit_transform(", ".partial_fit(", "read_csv(\"data/"]
    assert all(token not in source for token in forbidden)

