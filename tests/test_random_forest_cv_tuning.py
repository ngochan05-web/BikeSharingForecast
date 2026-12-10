from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import random_forest_cv_tuning as tuning


def _fold_rows(candidate_id="rf_cv_001"):
    return [
        {"candidate_id": candidate_id, "fold_id": f"fold_{i}",
         "raw_mae": float(i) + 0.5, "clipped_mae": float(i), "clipped_rmse": float(i + 1),
         "clipped_r2": 0.5, "negative_prediction_count": 0,
         "fit_seconds": 0.1, "predict_seconds": 0.01}
        for i in range(1, 6)
    ]


def _oof(candidate_id="rf_cv_001"):
    return [
        {"candidate_id": candidate_id, "actual": 2.0, "raw_prediction": 1.0,
         "clipped_prediction": 1.0}
        for _ in range(3)
    ]


def test_authorization_requires_explicit_permission():
    with pytest.raises(PermissionError):
        tuning.validate_authorization({"candidate_budget": 20, "fold_count": 5})


def test_authorization_rejects_expanded_budget():
    with pytest.raises(ValueError):
        tuning.validate_authorization({"explicit_user_authorization": True, "candidate_budget": 324,
                                       "fold_count": 5, "outer_validation_used": False, "test_used": False})


def test_authorization_rejects_validation_or_test_access():
    with pytest.raises(ValueError):
        tuning.validate_authorization({"explicit_user_authorization": True, "candidate_budget": 20,
                                       "fold_count": 5, "outer_validation_used": True, "test_used": False})


def test_candidate_proposal_is_frozen_and_unique():
    candidates = tuning.load_candidates()
    assert len(candidates) == 20
    assert len({c["configuration_fingerprint"] for c in candidates}) == 20
    assert candidates[0]["candidate_id"] == "rf_cv_001"


def test_candidate_none_depth_is_deserialized_as_none():
    candidates = tuning.load_candidates()
    assert any(c["max_depth"] is None for c in candidates)


def test_candidate_loader_rejects_changed_proposal(tmp_path):
    source = tuning.PREP / "random_forest_cv_candidate_proposal.csv"
    frame = __import__("pandas").read_csv(source)
    frame.loc[0, "n_estimators"] = 200
    altered = tmp_path / "candidate.csv"
    frame.to_csv(altered, index=False)
    with pytest.raises(ValueError):
        tuning.load_candidates(altered)


def test_completed_candidate_metrics_use_population_sd_and_pooled_predictions(monkeypatch):
    monkeypatch.setattr(tuning, "N_FOLDS", 5)
    monkeypatch.setattr(tuning, "EXPECTED_OOF_ROWS", 3)
    result = tuning.aggregate_candidate("rf_cv_001", _fold_rows(), _oof())
    assert result["mean_fold_mae"] == pytest.approx(3.0)
    assert result["std_fold_mae"] == pytest.approx(2 ** 0.5)
    assert result["pooled_oof_mae"] == pytest.approx(1.0)


def test_incomplete_candidate_cannot_be_aggregated(monkeypatch):
    monkeypatch.setattr(tuning, "N_FOLDS", 5)
    with pytest.raises(ValueError, match="five-fold"):
        tuning.aggregate_candidate("rf_cv_001", _fold_rows()[:4], _oof())


def test_incomplete_oof_candidate_cannot_be_aggregated(monkeypatch):
    monkeypatch.setattr(tuning, "EXPECTED_OOF_ROWS", 4)
    with pytest.raises(ValueError, match="OOF"):
        tuning.aggregate_candidate("rf_cv_001", _fold_rows(), _oof())


def test_candidate_ranking_excludes_incomplete_and_applies_mae(monkeypatch):
    monkeypatch.setattr(tuning, "N_FOLDS", 5)
    candidates = {"a": {"max_depth": 10, "min_samples_leaf": 1, "min_samples_split": 2,
                        "n_estimators": 200, "max_features": 1.0},
                  "b": {"max_depth": 20, "min_samples_leaf": 1, "min_samples_split": 2,
                        "n_estimators": 100, "max_features": 0.75}}
    rows = [{"candidate_id": "a", "n_folds": 5, "mean_fold_mae": 10.0, "std_fold_mae": 2.0},
            {"candidate_id": "b", "n_folds": 4, "mean_fold_mae": 1.0, "std_fold_mae": 0.0}]
    ranked = tuning.rank_candidates(rows, candidates)
    assert [r["candidate_id"] for r in ranked] == ["a"]


def test_tie_break_uses_population_variation_then_complexity(monkeypatch):
    monkeypatch.setattr(tuning, "N_FOLDS", 5)
    candidates = {"a": {"max_depth": 10, "min_samples_leaf": 1, "min_samples_split": 2,
                        "n_estimators": 200, "max_features": 1.0},
                  "b": {"max_depth": 20, "min_samples_leaf": 1, "min_samples_split": 2,
                        "n_estimators": 100, "max_features": 0.75}}
    rows = [{"candidate_id": "a", "n_folds": 5, "mean_fold_mae": 10.0, "std_fold_mae": 1.0},
            {"candidate_id": "b", "n_folds": 5, "mean_fold_mae": 10.0 + 1e-11, "std_fold_mae": 0.5}]
    assert tuning.rank_candidates(rows, candidates)[0]["candidate_id"] == "b"


def test_checkpoint_write_and_valid_reuse(tmp_path):
    path = tmp_path / "checkpoint.json"
    payload = {"candidate_id": "c1", "fold_id": "fold_1", "status": "completed", "rows": []}
    tuning.write_checkpoint(path, payload)
    loaded = tuning.read_checkpoint(path, {"candidate_id": "c1", "fold_id": "fold_1"})
    assert loaded["status"] == "completed"


def test_checkpoint_rejects_fingerprint_mismatch(tmp_path):
    path = tmp_path / "checkpoint.json"
    tuning.write_checkpoint(path, {"candidate_id": "c1", "fold_id": "fold_1", "status": "completed", "rows": []})
    with pytest.raises(ValueError, match="candidate_id"):
        tuning.read_checkpoint(path, {"candidate_id": "c2"})


def test_checkpoint_rejects_corruption(tmp_path):
    path = tmp_path / "checkpoint.json"
    tuning.write_checkpoint(path, {"candidate_id": "c1", "fold_id": "fold_1", "status": "completed", "rows": []})
    value = json.loads(path.read_text(encoding="utf-8")); value["rows"].append({"actual": 99})
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        tuning.read_checkpoint(path, {})


def test_strict_json_rejects_nan(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(ValueError):
        tuning._json_load(path)


def test_default_entrypoint_does_not_run_research(monkeypatch, capsys):
    monkeypatch.setattr(tuning, "preflight", lambda **kwargs: (_ for _ in ()).throw(AssertionError("research preflight called")))
    monkeypatch.setattr(tuning, "run_tuning", lambda **kwargs: (_ for _ in ()).throw(AssertionError("research run called")))
    assert tuning.main([]) == 0
    assert "no research data loaded" in capsys.readouterr().out


def test_integrity_status_does_not_claim_academic_acceptance():
    pf = {"authorization": {"explicit_user_authorization": True, "dataset_fingerprint_sha256": "x"},
          "outer_validation_or_test_loaded": False}
    checks = tuning._integrity_rows([], [], [], [], [], [], pf)
    assert any(row["status"] == "FAIL" for row in checks)  # incomplete synthetic evidence is not promoted to PASS
    assert "academic_acceptance" not in {row["check_id"] for row in checks}
