import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import outer_validation_research as research
from src.cv_artifact_serialization import (
    build_checkpoint_payload,
    build_prediction_records,
    read_checkpoint,
    write_checkpoint_atomic,
)
from src.metrics import calculate_regression_metrics
from src.linear_regression_cv import _synthetic_fold_fixture, fit_linear_regression_cv
from src.outer_validation_evaluation import REQUIRED_METHODS


def _synthetic_csv_rows():
    rows = []
    stamps = pd.date_range("2020-01-01 00:00:00", periods=7, freq="h")
    for i, stamp in enumerate(stamps):
        rows.append({
            "instant": i + 1, "timestamp": stamp.isoformat(sep=" "), "season": 1,
            "yr": 0, "mnth": 1, "hr": stamp.hour, "holiday": 0,
            "weekday": int(stamp.day_of_week), "workingday": int(stamp.day_of_week < 5),
            "weathersit": 1, "temp": 0.5, "atemp": 0.5, "hum": 0.5,
            "windspeed": 0.1,
            "cnt": float(i + 1) if i < 5 else "DO_NOT_PARSE_TEST_TARGET",
        })
    return rows


def test_confirmed_policy_is_scoped_and_does_not_select_or_open_test():
    policy = research.CONFIRMED_SELECTION_POLICY
    assert policy["status"] == "confirmed_for_step_7f3_only"
    assert policy["candidate_methods"] == list(REQUIRED_METHODS)
    assert policy["remaining_tie"] == "group_review_required"
    assert policy["no_tie_break_by_cv_sd_or_method_id"] is True
    assert policy["outer_test_access"] is False
    assert policy["final_model_selection_in_7f3"] is False
    assert policy["academic_acceptance"] is False


def test_research_authorization_guard_denies_before_loader(monkeypatch):
    called = []
    monkeypatch.setattr(research, "_load_scoped_dataset", lambda *_: called.append("loader"))
    with pytest.raises(PermissionError, match="Research execution denied"):
        research.guarded_scoped_load({}, "synthetic-fingerprint")
    assert called == []


def test_scoped_loader_reads_only_train_and_validation_rows(tmp_path, monkeypatch):
    path = tmp_path / "synthetic.csv"
    pd.DataFrame(_synthetic_csv_rows()).to_csv(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(research, "DATA_PATH", path)
    monkeypatch.setattr(research, "EXPECTED_DATASET_SHA256", digest)
    monkeypatch.setattr(research, "TRAIN_ROWS", 3)
    monkeypatch.setattr(research, "VALIDATION_ROWS", 2)
    monkeypatch.setattr(research, "SCOPED_ROWS", 5)
    monkeypatch.setattr(research, "TRAIN_START", "2020-01-01 00:00:00")
    monkeypatch.setattr(research, "TRAIN_END", "2020-01-01 02:00:00")
    monkeypatch.setattr(research, "VALIDATION_START", "2020-01-01 03:00:00")
    monkeypatch.setattr(research, "VALIDATION_END", "2020-01-01 04:00:00")
    monkeypatch.setattr(research, "TEST_START", "2020-01-01 05:00:00")
    loaded = research._load_scoped_dataset(digest)
    assert loaded["scoped_row_count"] == 5
    assert len(loaded["train_y"]) == 3
    assert len(loaded["validation_y"]) == 2
    assert loaded["outer_test_target_rows_parsed"] == 0
    assert loaded["validation_metadata"]["timestamp"].max() == pd.Timestamp("2020-01-01 04:00:00")


def test_guarded_scoped_load_rejects_fingerprint_mismatch_before_loader(monkeypatch):
    called = []
    monkeypatch.setattr(research, "_load_scoped_dataset", lambda *_: called.append("loader"))
    flags = {key: True for key in (
        "input_handoff_valid", "pipeline_handoff_valid", "selection_policy_approved",
        "candidate_eligibility_approved", "evaluation_plan_confirmed",
        "configuration_fingerprints_valid", "protected_split_valid",
        "explicit_research_execution_authorized",
    )}
    with pytest.raises(PermissionError, match="Dataset fingerprint"):
        research.guarded_scoped_load(flags, "wrong-fingerprint")
    assert called == []


def test_prediction_checkpoint_binds_method_fold_fingerprints_and_typed_timestamps(tmp_path):
    timestamps = list(pd.date_range("2024-03-01", periods=3, freq="h"))
    rows = build_prediction_records(candidate_id="synthetic_method", fold_id="synthetic_fold",
                                    row_identifiers=[8, 10, 15], timestamps=timestamps,
                                    actual=[2, 4, 8], raw_prediction=[-1, 4, 7],
                                    clipped_prediction=[0, 4, 7])
    payload = build_checkpoint_payload(candidate_id="synthetic_method", fold_id="synthetic_fold",
        configuration_fingerprint="cfg", dataset_fingerprint="synthetic-data",
        contract_fingerprint="contract", candidate_proposal_fingerprint="registry",
        attempt_id="synthetic-attempt", rows=rows,
        fold_metrics={"raw": {"mae": 1.0}, "clipped": {"mae": 1.0}}, diagnostics={"scope": "synthetic"})
    checkpoint = tmp_path / "synthetic.json"
    write_checkpoint_atomic(checkpoint, payload)
    loaded = read_checkpoint(checkpoint, expected={"candidate_id": "synthetic_method", "fold_id": "synthetic_fold",
                                                    "configuration_fingerprint": "cfg", "dataset_fingerprint": "synthetic-data"})
    assert [row["row_identifier"] for row in loaded["rows"]] == [8, 10, 15]
    assert [row["timestamp"] for row in loaded["rows"]] == [value.isoformat(sep=" ") for value in timestamps]
    with pytest.raises(ValueError, match="provenance mismatch"):
        read_checkpoint(checkpoint, expected={"candidate_id": "other_method"})


def test_prediction_identity_order_and_timestamp_are_not_reconstructed_from_index():
    timestamps = list(pd.date_range("2024-03-02", periods=3, freq="h"))
    rows = build_prediction_records(candidate_id="m", fold_id="f", row_identifiers=[20, 25, 30],
                                    timestamps=timestamps, actual=[1, 2, 3], raw_prediction=[1, 2, 3])
    assert rows[1]["row_identifier"] == 25
    assert rows[1]["timestamp"] == "2024-03-02 01:00:00"
    assert rows[1]["forecast_origin"] == "2024-03-02 00:00:00"
    assert rows[1]["forecast_hour_index"] == 1


def test_raw_clipped_metric_contract_and_undefined_r2_are_preserved():
    actual = pd.Series([0.0, 1.0, 2.0], index=[4, 5, 6])
    raw = np.array([-1.0, 1.0, 2.0])
    clipped = np.maximum(raw, 0.0)
    raw_metrics = calculate_regression_metrics(actual, pd.Series(raw, index=actual.index))
    clipped_metrics = calculate_regression_metrics(actual, pd.Series(clipped, index=actual.index))
    assert raw_metrics["mae"] == pytest.approx(1 / 3)
    assert clipped_metrics["mae"] == pytest.approx(0.0)
    assert raw_metrics["r2_status"] == "defined"
    undefined = calculate_regression_metrics(pd.Series([5.0, 5.0]), pd.Series([5.0, 6.0]))
    assert undefined["r2"] is None
    assert "undefined" in undefined["r2_status"]


def test_execution_budget_fails_closed_before_ninth_fit_or_predict(tmp_path, monkeypatch):
    # Keep the existing node ID stable; the authorized supplement moves the cap
    # from eight to nine total calls, so the actual rejected call is number ten.
    monkeypatch.setattr(research, "OUTPUT_DIR", tmp_path)
    events = [{"method_id": f"method_{i}", "fit_calls": 1, "predict_calls": 1,
               "status": "checkpoint_complete"} for i in range(9)]
    research._atomic_execution_log(events, "synthetic-run", "synthetic-config")
    assert (tmp_path / "outer_validation_execution_log.json").is_file()
    events.append({"method_id": "excess", "fit_calls": 1, "predict_calls": 1, "status": "failed"})
    with pytest.raises(RuntimeError, match="budget exceeded"):
        research._atomic_execution_log(events, "synthetic-run", "synthetic-config")
    assert (tmp_path / "outer_validation_execution_log.json").is_file()


def test_atomic_artifact_probe_uses_temp_file_and_readback(tmp_path):
    research._atomic_write_probe(tmp_path)
    assert not list(tmp_path.glob(".7f3_write_probe_*.tmp"))
    assert not list(tmp_path.glob(".7f3_write_probe_*.tmp.moved"))


def test_final_selection_and_test_remain_locked_in_7f3_handoff_contract():
    source = Path("src/outer_validation_research.py").read_text(encoding="utf-8")
    assert '"final_model_selected": False' in source
    assert '"test_evaluated": False' in source
    assert '"ready_for_test_execution": False' in source
    assert '"academic_acceptance": False' in source


def test_outer_test_target_is_not_used_by_scoped_loader_source():
    source = Path("src/outer_validation_research.py").read_text(encoding="utf-8")
    start = source.index("def _load_scoped_dataset")
    end = source.index("def guarded_scoped_load", start)
    loader = source[start:end]
    assert "nrows=SCOPED_ROWS" in loader
    assert "usecols=usecols" in loader
    assert "casual" not in loader and "registered" not in loader


def test_preprocessing_diagnostics_use_engineered_validation_categories():
    X_train, y_train, X_validation, _ = _synthetic_fold_fixture(0.0)
    model = fit_linear_regression_cv(X_train, y_train)
    diagnostics, names = research._preprocessing_diagnostics(
        "linear_regression_cv", model, X_train, X_validation
    )
    assert diagnostics["engineered_feature_count"] == 18
    assert diagnostics["raw_feature_count"] == 11
    assert "day_period" in diagnostics["unknown_validation_category_counts"]
    assert "hour_workingday" in diagnostics["unknown_validation_category_counts"]
    assert len(names) == diagnostics["transformed_feature_count"]
