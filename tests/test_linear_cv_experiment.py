import json
import hashlib

import numpy as np
import pandas as pd
import pytest

from src.cv_feature_engineering import CV_CATEGORICAL_FEATURES, CV_RAW_FEATURES
from src.linear_cv_experiment import (
    BASELINE_METHODS,
    _append_execution_attempt,
    _build_baseline_comparison,
    _build_target_assessment,
    _fold_data,
    _matrix_info,
    _refresh_execution_summary,
    _strict_load,
    _update_execution_attempt,
    _write_json,
    calculate_unknown_categories,
    main,
    run_preflight,
    summarize_metrics,
)
from src import linear_cv_experiment as experiment


def _small_raw_frame(rows=4):
    return pd.DataFrame(
        {
            "season": [1] * rows,
            "mnth": [1] * rows,
            "hr": list(range(rows)),
            "holiday": [0] * rows,
            "weekday": [1] * rows,
            "workingday": [1] * rows,
            "weathersit": [1] * rows,
            "temp": np.linspace(0.1, 0.8, rows),
            "atemp": np.linspace(0.2, 0.9, rows),
            "hum": np.linspace(0.3, 0.6, rows),
            "windspeed": np.linspace(0.05, 0.2, rows),
            "cnt": np.arange(rows, dtype=float) + 10,
            "timestamp": pd.date_range("2011-01-01", periods=rows, freq="h"),
        }
    )


def test_summary_uses_population_sd_and_pooled_metrics():
    fold_metrics = pd.DataFrame(
        [
            {"fold_id": "f1", "prediction_policy": p, "mae": 1.0, "rmse": 1.0, "r2": 0.5, "r2_defined": True}
            for p in ("raw", "clipped")
        ]
        + [
            {"fold_id": "f2", "prediction_policy": p, "mae": 3.0, "rmse": 3.0, "r2": 0.1, "r2_defined": True}
            for p in ("raw", "clipped")
        ]
    )
    actual = pd.Series([1.0, 2.0, 3.0, 4.0])
    prediction = pd.Series([1.0, 2.0, 1.0, 1.0])
    result = summarize_metrics(fold_metrics, actual, prediction, prediction_policy="clipped")
    assert result["mean_fold_mae"] == 2.0
    assert result["std_fold_mae"] == 1.0
    assert result["pooled_oof_mae"] == pytest.approx(1.25)
    assert result["n_folds"] == 2


def test_summary_rejects_unknown_prediction_policy():
    with pytest.raises(ValueError):
        summarize_metrics(pd.DataFrame(), pd.Series([1]), pd.Series([1]), prediction_policy="test")


def test_unknown_category_rows_are_counted_without_assuming_zero():
    train = pd.DataFrame({"season": [1, 1, 2], "hr": [0, 1, 1]})
    validation = pd.DataFrame({"season": [1, 3, 3, 2], "hr": [0, 1, 2, 3]})
    categories = {"season": [1, 2], "hr": [0, 1]}
    rows = calculate_unknown_categories(train, validation, categories, "fold_x")
    season = next(row for row in rows if row["categorical_feature"] == "season")
    hour = next(row for row in rows if row["categorical_feature"] == "hr")
    assert season["unknown_category_count"] == 1
    assert season["unknown_row_count"] == 2
    assert json.loads(season["unknown_categories"]) == [3]
    assert hour["unknown_category_count"] == 2
    assert hour["unknown_row_count"] == 2


def test_fold_data_uses_only_membership_rows_and_preserves_raw_schema():
    frame = _small_raw_frame()
    membership = pd.DataFrame(
        [
            {"fold_id": "fold_x", "timestamp": frame.loc[i, "timestamp"], "row_identifier": i, "split_role": role}
            for role, ids in (("train", [0, 1]), ("validation", [2, 3]))
            for i in ids
        ]
    )
    X_train, y_train, X_val, y_val, meta, train_part = _fold_data(frame, membership, "fold_x")
    assert list(X_train.columns) == list(CV_RAW_FEATURES)
    assert X_train.index.tolist() == [0, 1]
    assert y_train.index.tolist() == [0, 1]
    assert X_val.index.tolist() == [2, 3]
    assert y_val.tolist() == [12.0, 13.0]
    assert meta.timestamp.tolist() == frame.timestamp.iloc[2:4].tolist()
    assert train_part.timestamp.max() < meta.timestamp.min()


def test_fold_data_rejects_empty_or_overlapping_membership():
    frame = _small_raw_frame()
    membership = pd.DataFrame(
        [
            {"fold_id": "fold_x", "timestamp": frame.loc[0, "timestamp"], "row_identifier": 0, "split_role": "train"},
            {"fold_id": "fold_x", "timestamp": frame.loc[0, "timestamp"], "row_identifier": 0, "split_role": "validation"},
        ]
    )
    with pytest.raises(ValueError):
        _fold_data(frame, membership, "fold_x")


def test_target_assessment_keeps_threshold_and_strongest_baseline_separate():
    summary = pd.DataFrame(
        [
            {"prediction_policy": "clipped", "mean_fold_mae": 40.0, "pooled_oof_mae": 41.0},
            {"prediction_policy": "raw", "mean_fold_mae": 40.0, "pooled_oof_mae": 41.0},
        ]
    )
    baselines = pd.DataFrame(
        [
            {"method": "hourly_mean", "mean_fold_mae": 63.0, "pooled_oof_mae": 64.0},
            {"method": "hour_workingday_mean", "mean_fold_mae": 48.0, "pooled_oof_mae": 49.0},
            {"method": "global_mean", "mean_fold_mae": 109.0, "pooled_oof_mae": 110.0},
        ]
    )
    rows = _build_target_assessment(summary, baselines)
    assert len(rows) == 2
    assert rows[0]["target_mae"] == pytest.approx(50.4)
    assert rows[0]["target_achieved"] is True
    assert rows[0]["strongest_baseline_outperformed"] is True


def test_sparse_matrix_diagnostics_are_dynamic():
    from scipy.sparse import csr_matrix

    matrix = csr_matrix([[1.0, 0.0], [0.0, 2.0]])
    assert _matrix_info(matrix) == (2, 2, "csr_matrix", "float64", True)


def test_strict_json_writer_rejects_infinity(tmp_path):
    with pytest.raises(ValueError):
        _write_json(tmp_path / "bad.json", {"value": float("inf")})


def test_execution_attempt_updates_preserve_previous_failures(tmp_path):
    path = tmp_path / "execution.json"
    first = {"attempt_id": "failed-1", "status": "failed", "fit_calls": 1}
    second = {"attempt_id": "running-2", "status": "running", "fit_calls": 0}
    _append_execution_attempt(path, first)
    _append_execution_attempt(path, second)
    second["status"] = "completed"
    _update_execution_attempt(path, second)
    payload = _strict_load(path)
    assert [x["status"] for x in payload["attempts"]] == ["failed", "completed"]
    assert payload["attempts"][0]["fit_calls"] == 1
    summary = _refresh_execution_summary(path)
    assert summary["cumulative_fit_calls"] == 1
    assert summary["successful_attempt_fit_calls"] == 0
    assert summary["completed_attempt_count"] == 1


def _patch_preflight_files(tmp_path, monkeypatch, *, digest_override=None, ready=True):
    fingerprint = hashlib.sha256(b"synthetic-fingerprint-source").hexdigest()
    data_path = tmp_path / "fingerprint.bin"
    data_path.write_bytes(b"synthetic-fingerprint-source")
    handoff_path = tmp_path / "handoff.json"
    handoff_path.write_text(
        json.dumps({
            "ready_for_retrospective_linear_cv": ready,
            "ready_for_operational_forecast": False,
            "baseline_cv_completed": True,
            "academic_acceptance": False,
            "dataset_fingerprint_sha256": digest_override or fingerprint,
        }),
        encoding="utf-8",
    )
    contract_path = tmp_path / "contract.json"
    contract_path.write_text(json.dumps({"cv_policy_confirmed": True, "gap_hours": 0, "fold_count": 5}), encoding="utf-8")
    baseline_report_path = tmp_path / "baseline.json"
    baseline_report_path.write_text(json.dumps({"baseline_cv_completed": True, "outer_validation_or_test_targets_loaded": False}), encoding="utf-8")
    monkeypatch.setattr(experiment, "CONFIRMED_HANDOFF_PATH", handoff_path)
    monkeypatch.setattr(experiment, "CONTRACT_PATH", contract_path)
    monkeypatch.setattr(experiment, "FEATURE_SCHEMA_PATH", tmp_path / "schema.json")
    experiment.FEATURE_SCHEMA_PATH.write_text(
        json.dumps({"candidate_features": list(experiment.CV_CANDIDATE_FEATURES)}),
        encoding="utf-8",
    )
    monkeypatch.setattr(experiment, "BASELINE_REPORT_PATH", baseline_report_path)
    monkeypatch.setattr(experiment, "CLEANED_HOUR_DATA_PATH", data_path)
    monkeypatch.setattr(
        experiment,
        "validate_cv_research_handoff",
        lambda: {
            "dataset_fingerprint_sha256": fingerprint,
            "temporal_boundaries": {"train": {}, "validation": {}, "test": {}},
            "fold_count": 5,
            "gap_hours": 0,
        },
    )
    return fingerprint


def test_preflight_accepts_confirmed_retrospective_only_scope(tmp_path, monkeypatch):
    _patch_preflight_files(tmp_path, monkeypatch)
    result = run_preflight()
    assert result["status"] == "PASS"
    assert result["dataset_rows_loaded"] == 0
    assert result["ready_for_retrospective_linear_cv"] is True
    assert result["ready_for_operational_forecast"] is False


def test_preflight_rejects_fingerprint_mismatch_before_data_loading(tmp_path, monkeypatch):
    _patch_preflight_files(tmp_path, monkeypatch, digest_override="0" * 64)
    with pytest.raises(ValueError, match="fingerprint"):
        run_preflight()


def test_preflight_rejects_unconfirmed_readiness(tmp_path, monkeypatch):
    _patch_preflight_files(tmp_path, monkeypatch, ready=False)
    with pytest.raises(ValueError, match="not declared"):
        run_preflight()


def test_baseline_comparison_preserves_negative_improvement():
    fold_metrics = pd.DataFrame(
        [{"fold_id": "f1", "prediction_policy": "clipped", "mae": 60.0}]
    )
    summary = pd.DataFrame(
        [{"prediction_policy": "clipped", "mean_fold_mae": 60.0, "pooled_oof_mae": 60.0}]
    )
    baseline_fold = pd.DataFrame(
        [{"method": method, "fold_id": "f1", "mae": 50.0} for method in BASELINE_METHODS]
    )
    baseline_summary = pd.DataFrame(
        [{"method": method, "mean_fold_mae": 50.0, "pooled_oof_mae": 50.0} for method in BASELINE_METHODS]
    )
    rows = _build_baseline_comparison(fold_metrics, summary, baseline_fold, baseline_summary, pd.DataFrame())
    fold_row = next(row for row in rows if row["aggregation_scope"] == "fold")
    assert fold_row["improvement_pct"] == pytest.approx(-20.0)
    assert fold_row["candidate_better"] is False


def test_default_entrypoint_does_not_run_research_cv(monkeypatch, capsys):
    monkeypatch.setattr("src.linear_cv_experiment.run_research_cv", lambda: (_ for _ in ()).throw(AssertionError("must not run")))
    assert main([]) == 0
    assert "no research rows loaded" in capsys.readouterr().out
