from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
import pytest

from src.random_forest_cv_acceptance import (
    detect_epoch_nanosecond_serialization,
    recover_timestamp_rows,
)


def _fixture():
    stamps = pd.date_range("2011-01-01", periods=4, freq="h")
    membership = pd.DataFrame({
        "fold_id": ["fold_1"] * 4,
        "timestamp": stamps,
        "row_identifier": [10, 11, 12, 13],
        "split_role": ["validation"] * 4,
    })
    actual = pd.DataFrame({"fold_id": ["fold_1"] * 4, "timestamp": stamps, "actual": [1., 2., 3., 4.]})
    rows = pd.DataFrame({
        "candidate_id": ["rf_cv_x"] * 4,
        "fold_id": ["fold_1"] * 4,
        "row_identifier": [10, 11, 12, 13],
        "timestamp": [pd.Timestamp(int(i), unit="ns") for i in [10, 11, 12, 13]],
        "actual": [1., 2., 3., 4.],
        "raw_prediction": [1.5, 1.5, 3.5, 3.5],
        "clipped_prediction": [1.5, 1.5, 3.5, 3.5],
    })
    return rows, membership, actual


def test_detects_epoch_nanosecond_row_identifier_serialization():
    rows, _, _ = _fixture()
    found, count = detect_epoch_nanosecond_serialization(rows.timestamp, rows.row_identifier)
    assert found is True
    assert count == 4


def test_recovers_corrupt_timestamp_only_with_exact_membership_provenance():
    rows, membership, actual = _fixture()
    recovered = recover_timestamp_rows(rows, membership, actual)
    assert recovered.timestamp.tolist() == membership.timestamp.tolist()
    assert recovered.timestamp_serialization.eq("epoch_nanoseconds_from_row_identifier").all()
    assert recovered.forecast_origin.tolist() == [pd.Timestamp("2011-01-01")] * 4
    assert recovered.forecast_hour_index.tolist() == [0, 1, 2, 3]


def test_valid_original_timestamps_are_retained():
    rows, membership, actual = _fixture()
    rows["timestamp"] = membership.timestamp
    recovered = recover_timestamp_rows(rows, membership, actual)
    assert recovered.timestamp.tolist() == membership.timestamp.tolist()
    assert recovered.timestamp_serialization.eq("valid_timestamp").all()


def test_recovery_rejects_reordered_rows():
    rows, membership, actual = _fixture()
    with pytest.raises(ValueError, match="row identity/order"):
        recover_timestamp_rows(rows.iloc[::-1].reset_index(drop=True), membership, actual)


def test_recovery_rejects_actual_misalignment():
    rows, membership, actual = _fixture()
    rows.loc[1, "actual"] = 999
    with pytest.raises(ValueError, match="actual does not align"):
        recover_timestamp_rows(rows, membership, actual)


def test_recovery_rejects_missing_or_wrong_fold_membership():
    rows, membership, actual = _fixture()
    rows.loc[2, "row_identifier"] = 99
    rows.loc[2, "timestamp"] = pd.Timestamp(99, unit="ns")
    with pytest.raises(ValueError, match="row identity/order"):
        recover_timestamp_rows(rows, membership, actual)


def test_recovery_rejects_unrecognized_epoch_timestamp_without_provenance():
    rows, membership, actual = _fixture()
    rows.loc[0, "timestamp"] = pd.Timestamp("1970-01-01 00:00:00.000999")
    with pytest.raises(ValueError, match="unrecognized epoch-like"):
        recover_timestamp_rows(rows, membership, actual)


def test_acceptance_module_does_not_call_model_fit_or_predict():
    source = Path("src/random_forest_cv_acceptance.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
             and node.func.attr in {"fit", "predict", "fit_predict"}]
    assert calls == []
