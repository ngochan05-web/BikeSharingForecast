import json

import numpy as np
import pandas as pd
import pytest

from src.random_forest_cv_reporting import (
    _improvement,
    _metric,
    _restore_oof_timestamps,
    _select_prediction_policy,
    _strict_json_write,
    _write_observations,
)


def test_timestamp_recovery_uses_confirmed_fold_membership_without_mutating_source():
    membership = pd.DataFrame(
        {
            "fold_id": ["fold_1", "fold_1"],
            "row_identifier": [10, 11],
            "timestamp": pd.to_datetime(["2011-08-09 00:00", "2011-08-09 01:00"]),
            "split_role": ["validation", "validation"],
        }
    )
    source = pd.DataFrame(
        {
            "fold_id": ["fold_1", "fold_1"],
            "row_identifier": [10, 11],
            "timestamp": ["1970-01-01 00:00:00.000000010", "1970-01-01 00:00:00.000000011"],
            "actual": [12.0, 13.0],
        }
    )
    original = source.copy(deep=True)
    recovered, changed = _restore_oof_timestamps(source, membership)
    assert changed == 2
    assert recovered.timestamp.tolist() == pd.to_datetime(["2011-08-09 00:00", "2011-08-09 01:00"]).tolist()
    assert recovered.forecast_origin.tolist() == pd.to_datetime(["2011-08-09", "2011-08-09"]).tolist()
    assert recovered.forecast_hour_index.tolist() == [0, 1]
    pd.testing.assert_frame_equal(source, original)


def test_timestamp_recovery_rejects_unmapped_or_duplicate_membership():
    src = pd.DataFrame({"fold_id": ["fold_1"], "row_identifier": [99], "timestamp": ["bad"]})
    membership = pd.DataFrame({"fold_id": ["fold_1"], "row_identifier": [1], "timestamp": pd.to_datetime(["2011-01-01"]), "split_role": ["validation"]})
    with pytest.raises(ValueError, match="absent"):
        _restore_oof_timestamps(src, membership)
    duplicate = pd.concat([membership, membership], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        _restore_oof_timestamps(src, duplicate)


def test_metric_and_improvement_contracts():
    actual = pd.Series([1.0, 2.0, 5.0])
    pred = pd.Series([2.0, 2.0, 3.0])
    result = _metric(actual, pred)
    assert result["mae"] == pytest.approx(1.0)
    assert result["rmse"] == pytest.approx(np.sqrt(5.0 / 3.0))
    assert result["r2"] == pytest.approx(1.0 - 5.0 / (26.0 / 3.0))
    assert _improvement(100.0, 80.0) == pytest.approx(20.0)
    assert _improvement(0.0, 1.0) is None


def test_summary_policy_selection_uses_clipped_row_and_rejects_ambiguity():
    frame = pd.DataFrame({"prediction_policy": ["raw", "clipped"], "mean_fold_mae": [59.5, 53.5]})
    assert _select_prediction_policy(frame).mean_fold_mae == 53.5
    with pytest.raises(ValueError, match="exactly one"):
        _select_prediction_policy(pd.concat([frame, frame.iloc[[1]]], ignore_index=True))


def test_observation_generation_preserves_student_fields(tmp_path):
    path = tmp_path / "observations.csv"
    previous = _write_observations()
    previous.loc[0, "student_observation"] = "Nhận xét của nhóm"
    previous.loc[0, "student_decision"] = "KEEP"
    previous.loc[0, "student_reviewer"] = "Nhóm"
    previous.loc[0, "review_status"] = "REVIEWED"
    previous.to_csv(path, index=False)
    regenerated = _write_observations(path)
    row = regenerated.loc[regenerated.observation_id.eq("RF_CV_01")].iloc[0]
    assert row.student_observation == "Nhận xét của nhóm"
    assert row.student_decision == "KEEP"
    assert row.student_reviewer == "Nhóm"
    assert row.review_status == "REVIEWED"
    assert regenerated.student_observation.iloc[1:] .eq("").all()


def test_strict_json_rejects_non_finite_values(tmp_path):
    path = tmp_path / "strict.json"
    _strict_json_write(path, {"undefined_metric": float("nan")})
    assert json.loads(path.read_text(encoding="utf-8")) == {"undefined_metric": None}
    _strict_json_write(path, {"academic_acceptance": False, "ready": True})
    assert json.loads(path.read_text(encoding="utf-8")) == {"academic_acceptance": False, "ready": True}


def test_reporting_module_has_no_model_fit_or_predict_calls():
    from pathlib import Path
    source = Path("src/random_forest_cv_reporting.py").read_text(encoding="utf-8")
    assert ".fit(" not in source
    assert ".predict(" not in source
    assert "build_random_forest_cv_pipeline" not in source
