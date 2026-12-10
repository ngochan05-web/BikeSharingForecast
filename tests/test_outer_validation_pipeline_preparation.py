import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.final_model_selection_policy import TIE_POLICY, outer_validation_success, select_synthetic_candidate
from src.outer_validation_checkpoint import (
    build_synthetic_checkpoint,
    load_verified_checkpoint,
    write_synthetic_checkpoint,
)
from src.outer_validation_evaluation import (
    REQUIRED_METHODS,
    _read_registry,
    _strict_write,
    guarded_research_execution,
    make_synthetic_fixture,
    run_synthetic_evaluation,
    validate_evaluation_inputs,
    validate_prediction_alignment,
    verify_factories,
)


def test_all_eight_factories_are_fresh_cloneable_and_configuration_matched():
    checks = verify_factories()
    assert len(checks) == 8
    assert all(row["status"] == "PASS" and row["cloneable"] for row in checks)


def test_synthetic_fixture_uses_exact_raw_schema_and_disjoint_metadata():
    fixture = make_synthetic_fixture()
    validate_evaluation_inputs(fixture)
    assert fixture.train_X.shape == (96, 11)
    assert fixture.validation_X.shape == (48, 11)
    assert fixture.train_metadata["timestamp"].max() < fixture.validation_metadata["timestamp"].min()
    assert set(fixture.train_metadata.row_identifier).isdisjoint(fixture.validation_metadata.row_identifier)


def test_synthetic_input_rejects_target_or_metadata_as_model_input():
    fixture = make_synthetic_fixture()
    invalid_x = fixture.train_X.assign(cnt=fixture.train_y)
    invalid = fixture.__class__(invalid_x, fixture.train_y, fixture.train_metadata,
                                fixture.validation_X, fixture.validation_y,
                                fixture.validation_metadata, fixture.fixture_id)
    with pytest.raises(ValueError, match="exact confirmed raw feature order"):
        validate_evaluation_inputs(invalid)


def test_prediction_alignment_rejects_same_count_with_reordered_timestamp():
    fixture = make_synthetic_fixture()
    rows = [{"row_identifier": int(r.row_identifier), "timestamp": pd.Timestamp(r.timestamp).isoformat(sep=" "),
             "actual": float(fixture.validation_y.loc[index])}
            for index, r in fixture.validation_metadata.iterrows()]
    rows[0], rows[1] = rows[1], rows[0]
    with pytest.raises(ValueError, match="alignment mismatch"):
        validate_prediction_alignment(rows, fixture.validation_metadata, fixture.validation_y)


def test_research_execution_guard_denies_before_loader_or_evaluator():
    called = []
    with pytest.raises(PermissionError, match="Research execution denied"):
        guarded_research_execution({}, loader=lambda: called.append("loader"),
                                   evaluator=lambda data: called.append("evaluator"))
    assert called == []


def test_success_criterion_is_fold_local_input_and_zero_reference_is_undefined():
    assert outer_validation_success(10.0, 8.0)["achieved"] is True
    assert outer_validation_success(10.0, 8.01)["achieved"] is False
    result = outer_validation_success(0.0, 0.0)
    assert result["status"] == "undefined" and result["achieved"] is None


def test_synthetic_selection_requires_full_set_and_never_marks_final_model():
    rows = [
        {"method_id": name, "clipped_mae": mae, "clipped_rmse": 4.0, "clipped_r2": 0.5,
         "cv_population_sd_mae": 1.0, "complete": True, "eligible": True}
        for name, mae in (("b", 2.0), ("a", 2.0 + 1e-12))
    ]
    selected = select_synthetic_candidate(rows, expected_methods=["a", "b"], policy=TIE_POLICY)
    assert selected["selected_method_id"] is None
    assert selected["decision_status"] == "group_review_required"
    assert selected["remaining_tied_method_ids"] == ["a", "b"]
    assert selected["final_model_selected"] is False
    with pytest.raises(ValueError, match="complete unique"):
        select_synthetic_candidate(rows[:1], expected_methods=["a", "b"], policy=TIE_POLICY)
    with pytest.raises(PermissionError, match="synthetic fixtures only"):
        select_synthetic_candidate(rows, expected_methods=["a", "b"], policy=TIE_POLICY, scope="research")


def test_synthetic_checkpoint_round_trip_preserves_typed_timestamps_and_identity(tmp_path):
    timestamps = list(pd.date_range("2024-02-01", periods=3, freq="h"))
    payload = build_synthetic_checkpoint(
        method_id="fixture", configuration_fingerprint="cfg", row_identifiers=[11, 13, 17],
        timestamps=timestamps, actual=np.array([1.0, 2.0, 3.0]),
        raw_prediction=np.array([-1.0, 2.0, 4.0]), clipped_prediction=np.array([0.0, 2.0, 4.0]),
        metrics={"mae": 1.0}, diagnostics={"scope": "synthetic_only"}, synthetic_fingerprint="synthetic-fingerprint",
    )
    path = tmp_path / "checkpoint.json"
    write_synthetic_checkpoint(path, payload)
    loaded, _ = load_verified_checkpoint(path, expected={"candidate_id": "fixture", "fold_id": "synthetic_validation"})
    assert [row["row_identifier"] for row in loaded["rows"]] == [11, 13, 17]
    assert [row["timestamp"] for row in loaded["rows"]] == [value.isoformat(sep=" ") for value in timestamps]
    assert [row["actual"] for row in loaded["rows"]] == [1.0, 2.0, 3.0]
    assert [row["clipped_prediction"] for row in loaded["rows"]] == [0.0, 2.0, 4.0]


def test_synthetic_checkpoint_refuses_research_fingerprint(tmp_path):
    payload = build_synthetic_checkpoint(
        method_id="fixture", configuration_fingerprint="cfg", row_identifiers=[1],
        timestamps=[pd.Timestamp("2024-01-01")], actual=[1.0], raw_prediction=[1.0],
        clipped_prediction=[1.0], metrics={"mae": 0.0}, diagnostics={},
        synthetic_fingerprint="e921-research-fingerprint",
    )
    with pytest.raises(ValueError, match="Research dataset fingerprint"):
        write_synthetic_checkpoint(tmp_path / "research.json", payload)


def test_synthetic_run_writes_only_synthetic_rows_and_zero_research_accounting(tmp_path):
    result = run_synthetic_evaluation(tmp_path)
    assert result["method_count"] == len(REQUIRED_METHODS) == 8
    assert result["synthetic_fit_predict_accounting"]["synthetic_fit_calls_this_run"] == 8
    assert result["synthetic_fit_predict_accounting"]["synthetic_predict_calls_this_run"] == 8
    assert result["research_fit_predict_accounting"] == {"fits": 0, "predicts": 0}
    assert result["prediction_rows"] == 8 * 48
    assert all(row["scope"] == "synthetic_only" for row in result["predictions"])
    handoff = json.loads((tmp_path / "step7f3_handoff.json").read_text(encoding="utf-8"))
    assert handoff["research_execution_authorized"] is False
    assert handoff["academic_acceptance"] is False


def test_synthetic_checkpoint_resume_reuses_without_fit_or_predict(tmp_path, monkeypatch):
    run_synthetic_evaluation(tmp_path)
    import src.outer_validation_evaluation as evaluation

    def forbidden(*args, **kwargs):
        raise AssertionError("resume must not call fit/predict evaluator")

    monkeypatch.setattr(evaluation, "_evaluate_method", forbidden)
    result = evaluation.run_synthetic_evaluation(tmp_path)
    assert result["synthetic_fit_predict_accounting"]["synthetic_fit_calls_this_run"] == 0
    assert result["synthetic_fit_predict_accounting"]["synthetic_predict_calls_this_run"] == 0
    assert result["synthetic_fit_predict_accounting"]["synthetic_checkpoint_reuses_this_run"] == 8


def test_import_and_default_entrypoint_do_not_start_evaluation():
    source = Path("src/outer_validation_evaluation.py").read_text(encoding="utf-8")
    assert "--run-synthetic" in source
    assert "if not args.run_synthetic" in source


def test_strict_json_output_rejects_nonfinite_values(tmp_path):
    with pytest.raises(ValueError):
        _strict_write(tmp_path / "invalid.json", {"value": float("nan")})

