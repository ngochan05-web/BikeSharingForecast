import numpy as np
import pandas as pd
import pytest

from src.final_evaluation_synthetic import make_synthetic_provider
from src.final_refit_pipeline import METHOD_IDS, SyntheticExecutionLedger, create_synthetic_authorization, verify_preconditions
from src.final_test_evaluation import assess_success_criterion, evaluate_synthetic_methods, validate_prediction_bundle


def _bundle(metadata):
    frames = []
    for idx, method in enumerate(METHOD_IDS):
        raw = np.arange(len(metadata), dtype=float) + idx
        clipped = np.maximum(raw, 0)
        frame = pd.DataFrame({"method_id": method, "row_identifier": metadata.row_identifier.to_numpy(), "timestamp": metadata.timestamp.map(lambda x: x.isoformat(timespec="minutes")), "forecast_origin": metadata.forecast_origin.map(lambda x: x.isoformat(timespec="minutes")), "forecast_hour_index": metadata.forecast_hour_index.to_numpy(), "raw_prediction": raw, "clipped_prediction": clipped, "clipping_applied": raw != clipped})
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_prediction_alignment_and_metrics_without_rounding():
    provider = make_synthetic_provider()
    _, metadata = provider.test_features()
    bundle = _bundle(metadata)
    y = provider._test_y.copy()
    context = verify_preconditions()
    auth = create_synthetic_authorization(context)
    digests = tuple(f"{idx:064x}" for idx, _ in enumerate(METHOD_IDS, 1))
    metrics, _ = evaluate_synthetic_methods(bundle, metadata, y, auth=auth, ledger=SyntheticExecutionLedger(auth), method_ids=METHOD_IDS, verified_checkpoint_digests=digests)
    first = bundle.loc[bundle.method_id == METHOD_IDS[0]].set_index("row_identifier")
    actual = pd.DataFrame({"row_identifier": metadata.row_identifier, "actual": y.to_numpy()}).set_index("row_identifier")
    expected_mae = np.mean(np.abs(actual.actual - first.clipped_prediction))
    got = metrics.query("method_id == @METHOD_IDS[0] and prediction_type == 'clipped'").iloc[0].mae
    assert got == expected_mae


def test_bundle_rejects_reordered_or_duplicate_identity():
    provider = make_synthetic_provider()
    X, meta = provider.test_features()
    bundle = _bundle(meta)
    validate_prediction_bundle(bundle, meta, METHOD_IDS)
    bad = bundle.copy()
    bad.loc[0, "timestamp"] = "2099-01-01T00:00"
    with pytest.raises(ValueError):
        validate_prediction_bundle(bad, meta, METHOD_IDS)
    with pytest.raises(ValueError):
        validate_prediction_bundle(pd.concat([bundle, bundle.iloc[[0]]]), meta, METHOD_IDS)


@pytest.mark.parametrize("index_kind", ["range", "nonconsecutive", "datetime"])
def test_temporal_identity_is_independent_of_dataframe_index(index_kind):
    provider = make_synthetic_provider()
    X, meta = provider.test_features()
    if index_kind == "range":
        new_index = pd.RangeIndex(len(X))
    elif index_kind == "nonconsecutive":
        new_index = pd.Index(np.arange(len(X)) * 3 + 17)
    else:
        new_index = pd.DatetimeIndex(meta.timestamp)
    meta.index = new_index
    X.index = new_index
    bundle = _bundle(meta)
    validate_prediction_bundle(bundle, meta, METHOD_IDS)


def test_forecast_identity_contract_rejects_invalid_timestamp_origin_hour_and_missing_rows():
    provider = make_synthetic_provider()
    _, meta = provider.test_features()
    baseline = _bundle(meta)
    invalid_edits = [
        ("timestamp", "2099-01-01T00:00"),
        ("forecast_origin", "2024-02-02T01:00"),
        ("forecast_hour_index", 99),
    ]
    for column, value in invalid_edits:
        bad = baseline.copy()
        bad.loc[0, column] = value
        with pytest.raises(ValueError):
            validate_prediction_bundle(bad, meta, METHOD_IDS)
    with pytest.raises(ValueError):
        validate_prediction_bundle(baseline.iloc[1:], meta, METHOD_IDS)


def test_target_alignment_and_evaluation_authorization():
    provider = make_synthetic_provider()
    _, meta = provider.test_features()
    y = provider._test_y.copy()
    bundle = _bundle(meta)
    context = verify_preconditions()
    auth = create_synthetic_authorization(context)
    ledger = SyntheticExecutionLedger(auth)
    digests = tuple(f"{idx:064x}" for idx, _ in enumerate(METHOD_IDS, 1))
    metrics, assessment = evaluate_synthetic_methods(bundle, meta, y, auth=auth, ledger=ledger, method_ids=METHOD_IDS, verified_checkpoint_digests=digests)
    assert len(metrics) == 8
    assert set(metrics.prediction_type) == {"raw", "clipped"}
    assert len(assessment) == 4
    assert ledger.evaluation_operations == 4
    with pytest.raises(ValueError):
        evaluate_synthetic_methods(bundle, meta, pd.Series(y.to_numpy(), index=y.index + 1), auth=auth, ledger=ledger, method_ids=METHOD_IDS, verified_checkpoint_digests=digests)


@pytest.mark.parametrize("candidate,expected", [(80.0, True), (79.0, True), (80.01, False), (110.0, False)])
def test_twenty_percent_success_rule(candidate, expected):
    result = assess_success_criterion(100.0, candidate)
    assert result["target_mae"] == 80.0
    assert result["criterion_met"] is expected


def test_success_rule_handles_zero_reference_and_invalid_metrics():
    assert assess_success_criterion(0.0, 0.0)["criterion_met"] is None
    with pytest.raises(ValueError):
        assess_success_criterion(100.0, -1.0)

