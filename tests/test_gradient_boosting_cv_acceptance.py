"""Synthetic regression checks for Gradient Boosting CV acceptance helpers."""
from __future__ import annotations

import json
import ast
import inspect

import numpy as np
import pandas as pd
import pytest

from src.gradient_boosting_cv_acceptance import (
    rank_candidate_summaries,
    recompute_metrics_from_oof,
    recompute_reference_metrics,
    handoff_readiness,
    main,
    run_acceptance,
    strict_json_dump,
    strict_json_load,
    reporting_accounting_consistent,
    validate_oof_error_columns,
    verify_reuse_record,
    verify_timestamp_rows,
)


def _timestamps() -> tuple[pd.DataFrame, pd.DataFrame]:
    reference = pd.DataFrame({
        "fold_id": ["fold_1", "fold_1"],
        "row_identifier": [100, 101],
        "timestamp": pd.to_datetime(["2020-01-01 00:00", "2020-01-01 01:00"]),
        "forecast_origin": pd.to_datetime(["2020-01-01", "2020-01-01"]),
        "forecast_hour_index": [0, 1],
        "actual": [3.0, 5.0],
    })
    candidate = reference.copy().iloc[::-1].reset_index(drop=True)
    candidate["candidate_id"] = "gb_cv_001"
    candidate["actual_candidate"] = candidate["actual"]
    candidate["raw_prediction"] = [4.0, 2.0]
    return candidate, reference


def test_timestamp_alignment_uses_identity_not_row_order() -> None:
    candidate, reference = _timestamps()
    result = verify_timestamp_rows(candidate, reference, candidate_id="gb_cv_001").iloc[0]
    assert result.rows == 2
    assert bool(result.identity_aligned)
    assert bool(result.timestamp_aligned)
    assert bool(result.actual_aligned)
    assert bool(result.forecast_metadata_aligned)


@pytest.mark.parametrize("mutator", [
    lambda df: df.assign(timestamp=pd.to_datetime(["2020-01-01 03:00", "2020-01-01 01:00"])),
    lambda df: df.assign(actual_candidate=[9.0, 5.0]),
    lambda df: df.assign(forecast_hour_index=[2, 1]),
])
def test_timestamp_alignment_rejects_mismatched_evidence(mutator) -> None:
    candidate, reference = _timestamps()
    with pytest.raises(ValueError):
        verify_timestamp_rows(mutator(candidate), reference, candidate_id="gb_cv_001")


def test_recompute_metrics_checks_raw_and_clipped_fold_metrics() -> None:
    oof = pd.DataFrame({
        "candidate_id": ["gb_cv_001"] * 2,
        "fold_id": ["fold_1"] * 2,
        "row_identifier": [1, 2],
        "actual": [2.0, 4.0],
        "raw_prediction": [1.0, 5.0],
        "clipped_prediction": [1.0, 5.0],
    })
    from src.metrics import calculate_regression_metrics
    m = calculate_regression_metrics(oof.actual, oof.raw_prediction)
    saved = pd.DataFrame([
        {"candidate_id": "gb_cv_001", "fold_id": "fold_1", "prediction_type": "raw", **m},
        {"candidate_id": "gb_cv_001", "fold_id": "fold_1", "prediction_type": "clipped", **m},
    ])
    recalculated, maximum = recompute_metrics_from_oof(oof, saved)
    assert maximum == 0
    assert len(recalculated) == 4  # raw/clipped fold and pooled rows
    assert set(recalculated.level) == {"fold", "pooled_oof"}


def test_recompute_metrics_rejects_wrong_clipping_and_duplicate_identity() -> None:
    oof = pd.DataFrame({
        "candidate_id": ["gb_cv_001", "gb_cv_001"], "fold_id": ["f1", "f1"],
        "row_identifier": [1, 1], "actual": [1.0, 2.0],
        "raw_prediction": [1.0, 1.0], "clipped_prediction": [0.0, 1.0],
    })
    with pytest.raises(ValueError, match="Duplicate"):
        recompute_metrics_from_oof(oof, pd.DataFrame())


def test_recompute_metrics_rejects_inconsistent_clipping() -> None:
    oof = pd.DataFrame({
        "candidate_id": ["gb_cv_001", "gb_cv_001"], "fold_id": ["f1", "f1"],
        "row_identifier": [1, 2], "actual": [1.0, 2.0],
        "raw_prediction": [-1.0, 2.0], "clipped_prediction": [0.5, 2.0],
    })
    with pytest.raises(ValueError, match="clipping"):
        recompute_metrics_from_oof(oof, pd.DataFrame())


def test_oof_error_columns_must_match_clipped_prediction() -> None:
    frame=pd.DataFrame({"actual":[4.0],"clipped_prediction":[1.5],"residual":[2.5],"absolute_error":[2.5],"squared_error":[6.25]})
    assert validate_oof_error_columns(frame)
    frame.loc[0,"squared_error"]=7.0
    assert not validate_oof_error_columns(frame)


def test_reference_metrics_are_recomputed_from_oof_and_saved_summaries() -> None:
    from src.metrics import calculate_regression_metrics
    oof = pd.DataFrame({
        "fold_id": ["f1", "f1", "f2", "f2"],
        "actual": [1.0, 3.0, 2.0, 4.0],
        "raw_prediction": [0.0, 2.0, 1.0, 5.0],
        "clipped_prediction": [0.0, 2.0, 1.0, 5.0],
    })
    fold_rows = []
    for fold_id, part in oof.groupby("fold_id"):
        raw = calculate_regression_metrics(part.actual, part.raw_prediction)
        clipped = calculate_regression_metrics(part.actual, part.clipped_prediction)
        fold_rows.append({"fold_id": fold_id, **{f"raw_{k}": v for k, v in raw.items()}, **{f"clipped_{k}": v for k, v in clipped.items()}})
    summary_rows = []
    for kind, col in (("raw", "raw_prediction"), ("clipped", "clipped_prediction")):
        metrics = calculate_regression_metrics(oof.actual, oof[col])
        summary_rows.append({"prediction_type": kind, **{f"pooled_oof_{k}": v for k, v in metrics.items()}})
    recalculated, maximum = recompute_reference_metrics(oof, pd.DataFrame(fold_rows), pd.DataFrame(summary_rows))
    assert maximum == 0
    assert len(recalculated) == 6
    assert set(recalculated.candidate_id) == {"GB_REFERENCE"}


def test_candidate_ranking_uses_frozen_tie_breaks() -> None:
    frame = pd.DataFrame([
        {"candidate_id": "b", "clipped_mean_fold_mae": 1, "clipped_std_fold_mae": 2, "clipped_pooled_oof_mae": 3},
        {"candidate_id": "a", "clipped_mean_fold_mae": 1, "clipped_std_fold_mae": 2, "clipped_pooled_oof_mae": 3},
        {"candidate_id": "c", "clipped_mean_fold_mae": 1, "clipped_std_fold_mae": 1, "clipped_pooled_oof_mae": 9},
    ])
    assert rank_candidate_summaries(frame) == ["c", "a", "b"]


def test_reference_reuse_requires_complete_provenance_and_zero_new_calls() -> None:
    digest = "abc123"
    expected = {k: v for k, v in {
        "configuration_fingerprint": "cfg", "dataset_fingerprint": "data",
        "contract_fingerprint": "contract", "proposal_fingerprint": "proposal", "fold_id": "fold_1",
    }.items()}
    source = {"status": "complete", "fold_id": "fold_1"}
    record = {
        "candidate_id": "gb_cv_001", "original_candidate_id": "gb_cv_000", "fold_id": "fold_1",
        **expected, "source_checkpoint_sha256": digest, "new_fit_calls": 0, "new_predict_calls": 0, "status": "complete",
    }
    assert verify_reuse_record(record, source, digest, expected)
    assert not verify_reuse_record({**record, "new_fit_calls": 1}, source, digest, expected)
    assert not verify_reuse_record({**record, "source_checkpoint_sha256": "wrong"}, source, digest, expected)


def test_json_dump_normalizes_numpy_and_rejects_nonstandard_json(tmp_path) -> None:
    path = tmp_path / "strict.json"
    strict_json_dump(path, {"ok": np.bool_(True), "count": np.int64(2), "missing": float("nan")})
    assert strict_json_load(path) == {"ok": True, "count": 2, "missing": None}
    path.write_text('{"bad": NaN}', encoding="utf-8")
    with pytest.raises(ValueError):
        strict_json_load(path)


def test_handoff_readiness_never_implies_academic_or_operational_acceptance() -> None:
    blocked = handoff_readiness(False)
    assert blocked["ready_for_final_model_comparison_preparation"] is False
    assert blocked["academic_acceptance"] is False
    assert blocked["operational_readiness"] is False
    technical = handoff_readiness(True)
    assert technical["ready_for_final_model_comparison_preparation"] is True
    assert technical["academic_acceptance"] is False


def test_acceptance_rejects_logical_count_that_is_actually_metric_rows() -> None:
    inventory = {"logical_evaluations": 150, "raw_metric_rows": 150, "clipped_metric_rows": 150, "total_metric_rows": 300}
    assert reporting_accounting_consistent(150, inventory, 150)
    assert not reporting_accounting_consistent(300, inventory, 150)


def test_default_entrypoint_is_inert_and_acceptance_path_has_no_model_fit_predict(capsys) -> None:
    assert main([]) == 0
    assert "--run-acceptance" in capsys.readouterr().out
    tree = ast.parse(inspect.getsource(run_acceptance))
    model_calls = [
        node.func.attr for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"fit", "predict", "fit_predict"}
    ]
    assert model_calls == []
