import pandas as pd
import pytest

from src import gradient_boosting_cv_reporting as reporting


def _aligned_frames():
    reference = pd.DataFrame({
        "fold_id": ["fold_1", "fold_1"],
        "row_identifier": [10, 11],
        "timestamp": ["2011-01-01 00:00:00", "2011-01-01 01:00:00"],
        "forecast_origin": ["2011-01-01 00:00:00", "2011-01-01 00:00:00"],
        "forecast_hour_index": [0, 1],
        "actual": [2.0, 0.0],
    })
    candidate = pd.DataFrame({
        "candidate_id": ["synthetic" , "synthetic"],
        "fold_id": ["fold_1", "fold_1"],
        "row_identifier": [10, 11],
        "timestamp": ["2011-01-01 00:00:00", "2011-01-01 01:00:00"],
        "forecast_origin": ["2011-01-01 00:00:00", "2011-01-01 00:00:00"],
        "forecast_hour_index": [0, 1],
        "actual": [2.0, 0.0],
        "raw_prediction": [1.0, -1.0],
        "clipped_prediction": [1.0, 0.0],
        "residual": [1.0, 0.0],
    })
    return candidate, reference


def _metric_inventory(candidate_ids, fold_ids):
    return pd.DataFrame([
        {"candidate_id": candidate, "fold_id": fold, "prediction_type": variant}
        for candidate in candidate_ids for fold in fold_ids for variant in ("raw", "clipped")
    ])


def _execution_inventory(candidate_ids, fold_ids, reuse_pair=None):
    evaluations = []
    for candidate in candidate_ids:
        for fold in fold_ids:
            reused = (candidate, fold) == reuse_pair
            evaluations.append({"candidate_id": candidate, "fold_id": fold, "status": "COMPLETE",
                                "execution_type": "reference_checkpoint_reuse" if reused else "resume_checkpoint_reuse",
                                "fit_calls": 0, "predict_calls": 0})
    new_count = len(evaluations) - int(reuse_pair is not None)
    return {"completed_evaluations": evaluations, "logical_evaluations_complete": len(evaluations),
            "expected_logical_evaluations": len(evaluations), "successful_tuning_research_fits_total": new_count,
            "successful_tuning_research_predicts_total": new_count,
            "accounting": {"cumulative_tuning_fit_calls": new_count, "cumulative_tuning_predict_calls": new_count}}


def test_saved_oof_validation_uses_row_identity_and_checks_clipping():
    candidate, reference = _aligned_frames()
    result = reporting.validate_oof(candidate, reference, expected_candidates=1)
    assert result["total_rows"] == 2
    assert result["identity_aligned"] and result["timestamp_aligned"] and result["actual_aligned"]


def test_saved_oof_rejects_timestamp_actual_and_clipping_mismatch():
    candidate, reference = _aligned_frames()
    candidate.loc[0, "timestamp"] = "2011-01-01 02:00:00"
    with pytest.raises(ValueError, match="timestamp alignment"):
        reporting.validate_oof(candidate, reference, expected_candidates=1)
    candidate, reference = _aligned_frames()
    candidate.loc[0, "actual"] = 3.0
    with pytest.raises(ValueError, match="Actual alignment"):
        reporting.validate_oof(candidate, reference, expected_candidates=1)
    candidate, reference = _aligned_frames()
    candidate.loc[1, "clipped_prediction"] = 1.0
    with pytest.raises(ValueError, match="Clipping contract"):
        reporting.validate_oof(candidate, reference, expected_candidates=1)


def test_duplicate_or_unmapped_oof_identity_is_rejected():
    candidate, reference = _aligned_frames()
    candidate.loc[1, "row_identifier"] = 10
    with pytest.raises(ValueError, match="Duplicate"):
        reporting.validate_oof(candidate, reference, expected_candidates=1)
    candidate, reference = _aligned_frames()
    candidate.loc[1, "row_identifier"] = 99
    with pytest.raises(ValueError, match="identities outside"):
        reporting.validate_oof(candidate, reference, expected_candidates=1)


def test_observation_generation_preserves_student_fields(tmp_path):
    previous = pd.DataFrame([{
        "observation_id": "GB_CV_01", "student_observation": "nhóm đã nhập",
        "student_reviewer": "SV1", "review_status": "IN_REVIEW",
    }])
    path = tmp_path / "observations.csv"
    previous.to_csv(path, index=False)
    result = reporting._observations(path, {})
    row = result.loc[result.observation_id.eq("GB_CV_01")].iloc[0]
    assert row.student_observation == "nhóm đã nhập"
    assert row.student_reviewer == "SV1"
    assert row.review_status == "IN_REVIEW"
    assert result.student_observation.iloc[1:].eq("").all()


def test_default_entrypoint_is_inert(capsys, monkeypatch):
    monkeypatch.setattr(reporting, "build_report", lambda: pytest.fail("default entrypoint must not build reports"))
    assert reporting.main([]) == 0
    assert "--build-report" in capsys.readouterr().out


def test_candidate_fold_accounting_separates_evaluations_from_metric_rows_and_reuse():
    candidates = ["c1", "c2"]
    folds = ["f1", "f2"]
    result = reporting.validate_candidate_fold_metric_inventory(
        _metric_inventory(candidates, folds), candidates, folds,
        _execution_inventory(candidates, folds, reuse_pair=("c1", "f1")),
    )
    assert result == {"logical_evaluations": 4, "raw_metric_rows": 4, "clipped_metric_rows": 4,
                      "total_metric_rows": 8, "new_research_fits": 3,
                      "new_research_predicts": 3, "reference_reuse_count": 1,
                      "checkpoint_resume_reuse_count": 3,"new_fit_predict_calls_in_metadata_refresh": 0}


def test_candidate_fold_accounting_handles_30_by_5_without_conflating_300_metric_rows():
    candidates = [f"c{i:02d}" for i in range(30)]
    folds = [f"f{i}" for i in range(1, 6)]
    result = reporting.validate_candidate_fold_metric_inventory(_metric_inventory(candidates, folds), candidates, folds)
    assert result["logical_evaluations"] == 150
    assert result["raw_metric_rows"] == result["clipped_metric_rows"] == 150
    assert result["total_metric_rows"] == 300


@pytest.mark.parametrize("mutate, message", [
    (lambda df: pd.concat([df, df.iloc[[0]]], ignore_index=True), "Duplicate"),
    (lambda df: df.iloc[:-1], "coverage mismatch"),
    (lambda df: df.assign(candidate_id=df.candidate_id.mask(df.index == 0, "outside")), "outside frozen proposal"),
    (lambda df: df.assign(fold_id=df.fold_id.mask(df.index == 0, "outside")), "outside confirmed membership"),
    (lambda df: df.assign(prediction_type=df.prediction_type.mask(df.index == 0, "other")), "missing or unexpected"),
])
def test_candidate_fold_accounting_rejects_invalid_coverage(mutate, message):
    candidates, folds = ["c1", "c2"], ["f1", "f2"]
    with pytest.raises(ValueError, match=message):
        reporting.validate_candidate_fold_metric_inventory(mutate(_metric_inventory(candidates, folds)), candidates, folds)


def test_candidate_fold_accounting_rejects_execution_log_pair_mismatch():
    candidates, folds = ["c1", "c2"], ["f1", "f2"]
    execution = _execution_inventory(candidates, folds)
    execution["completed_evaluations"].pop()
    with pytest.raises(ValueError, match="coverage differs"):
        reporting.validate_candidate_fold_metric_inventory(_metric_inventory(candidates, folds), candidates, folds, execution)


def test_metadata_refresh_entrypoint_does_not_build_figures_or_full_report(monkeypatch, capsys):
    monkeypatch.setattr(reporting, "refresh_report_metadata", lambda: {"accounting": {"logical_evaluations": 4}, "research_fit_calls": 0, "research_predict_calls": 0, "plots_generated": 0})
    monkeypatch.setattr(reporting, "build_report", lambda: pytest.fail("metadata-only path must not rebuild tables or figures"))
    assert reporting.main(["--refresh-metadata"]) == 0
    assert '"plots_generated": 0' in capsys.readouterr().out
