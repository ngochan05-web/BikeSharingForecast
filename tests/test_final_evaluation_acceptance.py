"""Synthetic regression tests for read-only final evaluation acceptance."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.final_evaluation_acceptance import (
    AcceptanceError,
    readiness_from_checks,
    strict_json,
    validate_prediction_identities,
)


def _identity_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    timestamps = ["2012-08-08T00:00", "2012-08-08T02:00"]
    actual = pd.DataFrame({"row_identifier": ["r1", "r3"], "timestamp": timestamps, "actual": [3.0, 4.0]})
    pieces = []
    for method in ("global_mean", "hourly_mean", "hour_workingday_mean", "random_forest_reference"):
        pieces.append(pd.DataFrame({
            "method_id": method,
            "row_identifier": ["r1", "r3"],
            "timestamp": timestamps,
            "forecast_origin": ["2012-08-08T00:00", "2012-08-08T00:00"],
            "forecast_hour_index": [0, 2],
            "raw_prediction": [2.0, -1.0],
            "clipped_prediction": [2.0, 0.0],
        }))
    return pd.concat(pieces, ignore_index=True), actual


def test_valid_saved_prediction_identities_align_and_compute_errors():
    predictions, actual = _identity_fixture()
    aligned = validate_prediction_identities(predictions, actual)
    assert len(aligned) == 8
    row = aligned[(aligned.method_id == "global_mean") & (aligned.row_identifier == "r3")].iloc[0]
    assert row.residual == 4.0
    assert row.absolute_error == 4.0
    assert row.squared_error == 16.0


def test_duplicate_prediction_identity_is_rejected():
    predictions, actual = _identity_fixture()
    predictions = pd.concat([predictions, predictions.iloc[[0]]], ignore_index=True)
    with pytest.raises(AcceptanceError, match="Duplicate"):
        validate_prediction_identities(predictions, actual)


def test_actual_identity_mismatch_is_rejected():
    predictions, actual = _identity_fixture()
    actual.loc[0, "row_identifier"] = "wrong"
    with pytest.raises(AcceptanceError, match="do not match"):
        validate_prediction_identities(predictions, actual)


@pytest.mark.parametrize("field,value", [
    ("clipped_prediction", 1.0),
    ("forecast_origin", "2012-08-08T01:00"),
    ("forecast_hour_index", 24),
])
def test_invalid_clipping_or_forecast_identity_is_rejected(field, value):
    predictions, actual = _identity_fixture()
    predictions.loc[0, field] = value
    with pytest.raises(AcceptanceError):
        validate_prediction_identities(predictions, actual)


def test_readiness_requires_every_blocking_check_to_pass():
    assert readiness_from_checks([{"status": "PASS", "blocking": True}, {"status": "PENDING", "blocking": False}])
    assert not readiness_from_checks([{"status": "FAIL", "blocking": True}])
    assert not readiness_from_checks([{"status": "PENDING", "blocking": True}])


def test_strict_json_rejects_nan(tmp_path):
    artifact = tmp_path / "bad.json"
    artifact.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        strict_json(artifact)


def test_strict_json_accepts_valid_json(tmp_path):
    artifact = tmp_path / "ok.json"
    artifact.write_text(json.dumps({"academic_acceptance": False}), encoding="utf-8")
    assert strict_json(artifact) == {"academic_acceptance": False}


def test_imported_acceptance_logic_has_no_model_execution_api():
    # The acceptance module intentionally exposes no fit or predict runner.
    from src import final_evaluation_acceptance as module

    assert not hasattr(module, "fit")
    assert not hasattr(module, "predict")
    assert not hasattr(module, "load_model")

