"""Unit tests for the Step 5E reporting helpers; fixtures are not study data."""

import json

import pandas as pd
import pytest
from PIL import Image

from src import preparation_reporting as reporting


def schemas():
    raw_features = ["season", "mnth", "hr", "holiday", "weekday", "workingday",
                    "weathersit", "temp", "atemp", "hum", "windspeed"]
    derived = ["hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend",
               "is_rush_hour", "is_nonworking_peak", "day_period", "hour_workingday"]
    raw = {
        "raw_feature_columns": raw_features,
        "categorical_features": ["season", "mnth", "hr", "weekday", "weathersit"],
        "binary_features": ["holiday", "workingday"],
        "numerical_features": ["temp", "atemp", "hum", "windspeed"],
        "expected_dtypes": {**{c: "int64" for c in raw_features[:7]}, **{c: "float64" for c in raw_features[7:]}},
        "metadata_columns": ["timestamp"],
    }
    engineered = {
        "engineered_features": derived, "all_feature_columns": raw_features + derived,
        "categorical_features": raw["categorical_features"] + ["day_period", "hour_workingday"],
        "binary_features": raw["binary_features"] + ["is_weekend", "is_rush_hour", "is_nonworking_peak"],
        "numerical_features": raw["numerical_features"] + ["hour_sin", "hour_cos", "month_sin", "month_cos"],
    }
    return raw, engineered


def test_feature_schema_checks_complete_disjoint_groups():
    raw, engineered = schemas()
    result = reporting.validate_feature_schema_consistency(raw, engineered)
    assert result["total_feature_count"] == 20
    assert result["groups_disjoint_and_complete"] is True


def test_feature_schema_rejects_target_leakage():
    raw, engineered = schemas()
    engineered["all_feature_columns"].append("cnt")
    with pytest.raises(ValueError, match="11 cột gốc"):
        reporting.validate_feature_schema_consistency(raw, engineered)


def test_feature_schema_rejects_overlapping_groups():
    raw, engineered = schemas()
    engineered["binary_features"].append("season")
    with pytest.raises(ValueError, match="giao nhau"):
        reporting.validate_feature_schema_consistency(raw, engineered)


def test_strict_json_rejects_nonstandard_constants(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="không được phép"):
        reporting._strict_json(path)


def test_json_export_uses_null_for_undefined_numbers(tmp_path):
    path = tmp_path / "report.json"
    reporting.export_json(path, {"undefined": float("nan"), "value": 2})
    assert json.loads(path.read_text(encoding="utf-8")) == {"undefined": None, "value": 2}


def test_prediction_contract_separates_weather_availability():
    raw, engineered = schemas()
    contract = reporting.build_prediction_input_contract(raw, {"engineered_features": ["x"]})
    assert "temp" in contract["required_input_features"]
    assert "forecast" in contract["weather_availability_requirements"]
    assert contract["academic_review_status"] == "pending_student_review"


def test_modeling_handoff_does_not_claim_model_training():
    raw, engineered = schemas()
    handoff = reporting.build_modeling_handoff(
        {"train": 2, "validation": 1, "test": 1}, raw, {"engineered_features": ["c"]},
        {"linear": {"train": [2, 3]}}, [],
    )
    assert handoff["model_training_performed"] is False
    assert handoff["fitted_objects_included"] is False
    assert handoff["academic_review_status"] == "pending_student_review"


def test_manifest_checks_csv_json_and_png(tmp_path, monkeypatch):
    csv_path = tmp_path / "table.csv"
    csv_path.write_text("a,b\n1,2\n", encoding="utf-8")
    json_path = tmp_path / "report.json"
    json_path.write_text('{"ok": true}', encoding="utf-8")
    figures = tmp_path / "figures"
    figures.mkdir()
    for filename in reporting.FIGURE_NAMES:
        Image.new("RGB", (32, 24), "white").save(figures / filename, dpi=(300, 300))
    monkeypatch.setattr(reporting, "REPORT_FILES", {"table": csv_path, "report": json_path})
    monkeypatch.setattr(reporting, "PREPROCESSING_FIGURES_DIR", figures)
    manifest = reporting.validate_preparation_artifacts()
    assert len(manifest) == 8
    assert set(manifest.technical_status) == {"passed"}
    assert manifest.sha256.str.len().eq(64).all()


def test_manifest_rejects_missing_artifact(tmp_path, monkeypatch):
    monkeypatch.setattr(reporting, "REPORT_FILES", {"missing": tmp_path / "missing.csv"})
    monkeypatch.setattr(reporting, "PREPROCESSING_FIGURES_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        reporting.validate_preparation_artifacts()


def test_final_validation_requires_test_and_notebook_and_keeps_academic_review(tmp_path, monkeypatch):
    path = tmp_path / "final.json"
    path.write_text(json.dumps({"status": {}, "academic_review": {},
                                "consistency_checks": {"checks_failed": 0},
                                "technical_validation": {"module_execution": "passed"}}),
                    encoding="utf-8")
    monkeypatch.setattr(reporting, "PREPARATION_FINAL_REPORT_PATH", path)
    result = reporting.update_final_validation(
        {"status": "passed", "passed": 180},
        {"status": "passed", "executed_code_cells": 50},
        {"opened": 6, "technical_pngs": 6, "visual_review_completed": True},
    )
    assert result["status"]["technical_complete"] is True
    assert result["status"]["academic_review_complete"] is False
    assert result["status"]["modeling_started"] is False
    assert result["technical_validation"]["figure_review"]["opened"] == 6


def test_register_keeps_student_fields_and_marks_changed_evidence(monkeypatch):
    raw = {"raw_feature_columns": ["hr"], "numerical_features": [],
           "expected_dtypes": {"hr": "int64"}}
    engineered = {"engineered_features": [f"f{i}" for i in range(19)],
                  "all_feature_columns": ["hr", *[f"f{i}" for i in range(19)]],
                  "categorical_features": ["hr", *[f"f{i}" for i in range(19)]],
                  "binary_features": [], "numerical_features": []}
    summary = pd.DataFrame([{"feature_name": name, "train_unique_count": 1,
                             "train_missing_count": 0, "student_decision": "",
                             "review_status": "pending_student_review"}
                            for name in engineered["engineered_features"]])
    monkeypatch.setattr(reporting, "_load_report", lambda name: raw if name == "feature_schema" else engineered)
    monkeypatch.setattr(reporting, "_load_csv", lambda path: summary)
    monkeypatch.setattr(reporting, "_feature_evidence_index", lambda: {})
    prior = pd.DataFrame([{"candidate_feature": "hr", "student_decision": "keep after review",
                           "review_status": "student_reviewed", "evidence_signature": "old"}])
    result = reporting.build_feature_decision_register(prior)
    saved = result.set_index("candidate_feature").loc["hr"]
    assert saved.student_decision == "keep after review"
    assert saved.review_status == "pending_re_review"
    assert len(result) == 20


def test_register_uses_pending_status_and_blank_decisions(monkeypatch):
    raw = {"raw_feature_columns": ["hr"], "numerical_features": [],
           "expected_dtypes": {"hr": "int64"}}
    engineered = {"engineered_features": [f"f{i}" for i in range(19)],
                  "all_feature_columns": ["hr", *[f"f{i}" for i in range(19)]],
                  "categorical_features": ["hr", *[f"f{i}" for i in range(19)]],
                  "binary_features": [], "numerical_features": []}
    summary = pd.DataFrame([{"feature_name": name, "train_unique_count": 1,
                             "train_missing_count": 0, "student_decision": "",
                             "review_status": "pending_student_review"}
                            for name in engineered["engineered_features"]])
    monkeypatch.setattr(reporting, "_load_report", lambda name: raw if name == "feature_schema" else engineered)
    monkeypatch.setattr(reporting, "_load_csv", lambda path: summary)
    monkeypatch.setattr(reporting, "_feature_evidence_index", lambda: {})
    result = reporting.build_feature_decision_register()
    assert result.student_decision.eq("").all()
    assert result.review_status.eq("pending_student_review").all()

