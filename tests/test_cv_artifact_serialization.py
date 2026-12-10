import json

import numpy as np
import pandas as pd
import pytest

from src.cv_artifact_serialization import (
    build_checkpoint_payload,
    build_prediction_records,
    read_checkpoint,
    serialize_fold_boundary,
    serialize_timestamp_values,
    validate_checkpoint_payload,
    validate_prediction_records,
    write_checkpoint_atomic,
)


def _records():
    stamps = pd.date_range("2021-02-03 00:00", periods=4, freq="h")
    return build_prediction_records(candidate_id="gb_cv_001", fold_id="fold_1",
        row_identifiers=[11, 15, 20, 27], timestamps=stamps, actual=[1, 2, 3, 4],
        raw_prediction=[0, 1.5, -2, 3], clipped_prediction=[0, 1.5, 0, 3])


def _payload(rows=None):
    return build_checkpoint_payload(candidate_id="gb_cv_001", fold_id="fold_1",
        configuration_fingerprint="config", dataset_fingerprint="data", contract_fingerprint="contract",
        candidate_proposal_fingerprint="proposal", attempt_id="attempt", rows=rows or _records(),
        fold_metrics={"mae": 1.0}, diagnostics={"changed_prediction_count": 1})


def test_timestamp_serialization_accepts_typed_values_and_preserves_order():
    stamps = pd.date_range("2021-01-01", periods=2, freq="h")
    assert serialize_timestamp_values(stamps) == [x.isoformat(sep=" ") for x in stamps]
    assert serialize_fold_boundary(stamps[0], field_name="start").startswith("2021-01-01")


@pytest.mark.parametrize("value", [2, np.int64(8), 1.25])
def test_timestamp_serialization_rejects_numeric_positions(value):
    with pytest.raises(TypeError):
        serialize_timestamp_values([value])


def test_integer_index_is_not_interpreted_as_timestamp():
    with pytest.raises(TypeError):
        serialize_timestamp_values(pd.Index([0, 1, 2]))


def test_prediction_records_keep_row_identity_separate_from_timestamp():
    rows = _records()
    assert [r["row_identifier"] for r in rows] == [11, 15, 20, 27]
    assert rows[0]["timestamp"] == "2021-02-03 00:00:00"
    assert rows[0]["forecast_origin"] == "2021-02-03 00:00:00"
    assert [r["forecast_hour_index"] for r in rows] == [0, 1, 2, 3]
    assert rows[2]["raw_prediction"] == -2 and rows[2]["clipped_prediction"] == 0


def test_membership_alignment_uses_identity_and_timestamp_order():
    rows = _records(); stamps = pd.date_range("2021-02-03", periods=4, freq="h")
    validate_prediction_records(rows, expected_row_identifiers=[11, 15, 20, 27],
        expected_timestamps=stamps, fold_start=stamps[0], fold_end=stamps[-1])
    with pytest.raises(ValueError, match="alignment/order"):
        validate_prediction_records(rows[::-1], expected_row_identifiers=[11, 15, 20, 27],
            expected_timestamps=stamps, fold_start=stamps[0], fold_end=stamps[-1])


def test_out_of_fold_and_duplicate_timestamps_are_rejected():
    rows = _records(); stamps = pd.date_range("2021-02-03", periods=4, freq="h")
    with pytest.raises(ValueError, match="outside"):
        validate_prediction_records(rows, expected_row_identifiers=[11, 15, 20, 27],
            expected_timestamps=stamps, fold_start=stamps[1], fold_end=stamps[-1])
    with pytest.raises(ValueError, match="unique"):
        build_prediction_records(candidate_id="x", fold_id="f", row_identifiers=[1, 2],
            timestamps=[stamps[0], stamps[0]], actual=[1, 2], raw_prediction=[1, 2])


def test_checkpoint_round_trip_is_strict_and_no_overwrite(tmp_path):
    payload = _payload(); path = tmp_path / "checkpoint.json"
    write_checkpoint_atomic(path, payload)
    loaded = read_checkpoint(path, expected={"candidate_id": "gb_cv_001", "fold_id": "fold_1"})
    assert loaded["rows"] == payload["rows"]
    with pytest.raises(FileExistsError):
        write_checkpoint_atomic(path, payload)


def test_checkpoint_detects_actual_prediction_or_order_tampering():
    payload = _payload(); validate_checkpoint_payload(payload)
    tampered = json.loads(json.dumps(payload)); tampered["rows"][0]["actual"] = 99
    tampered["rows"][0]["residual"] = 99 - tampered["rows"][0]["clipped_prediction"]
    with pytest.raises(ValueError, match="SHA-256"):
        validate_checkpoint_payload(tampered)
    rows = _records(); rows[1], rows[2] = rows[2], rows[1]
    with pytest.raises(ValueError, match="alignment/order"):
        validate_prediction_records(rows, expected_row_identifiers=[11, 15, 20, 27],
            expected_timestamps=pd.date_range("2021-02-03", periods=4, freq="h"),
            fold_start="2021-02-03", fold_end="2021-02-03 03:00")


def test_missing_provenance_is_rejected():
    payload = _payload(); payload.pop("dataset_fingerprint")
    with pytest.raises(ValueError, match="lacks fields"):
        validate_checkpoint_payload(payload)
