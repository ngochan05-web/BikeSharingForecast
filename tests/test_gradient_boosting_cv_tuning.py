"""Small, data-free tests for the Gradient Boosting tuning helpers."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from src import gradient_boosting_cv_tuning as tuning


def test_ranking_uses_frozen_four_key_policy() -> None:
    rows = [
        {"candidate_id": "gb_cv_003", "valid_fold_count": 5, "mean_fold_clipped_mae": 2.0,
         "population_sd_clipped_mae": 1.0, "pooled_oof_clipped_mae": 2.0},
        {"candidate_id": "gb_cv_002", "valid_fold_count": 5, "mean_fold_clipped_mae": 2.0,
         "population_sd_clipped_mae": 1.0, "pooled_oof_clipped_mae": 2.0},
        {"candidate_id": "gb_cv_001", "valid_fold_count": 5, "mean_fold_clipped_mae": 1.0,
         "population_sd_clipped_mae": 9.0, "pooled_oof_clipped_mae": 9.0},
    ]
    ranked = tuning.rank_candidates(rows)
    assert [item["candidate_id"] for item in ranked] == ["gb_cv_001", "gb_cv_002", "gb_cv_003"]
    assert [item["rank"] for item in ranked] == [1, 2, 3]


def test_incomplete_candidate_cannot_be_ranked() -> None:
    with pytest.raises(ValueError, match="five valid folds"):
        tuning.rank_candidates([{"candidate_id": "partial", "valid_fold_count": 4,
            "mean_fold_clipped_mae": 1, "population_sd_clipped_mae": 1,
            "pooled_oof_clipped_mae": 1}])


def test_proposal_configuration_validates_fixed_and_tunable_parameters() -> None:
    config = {**tuning.REFERENCE_PARAMS, "warm_start": False}
    from src.cv_artifact_serialization import canonical_sha256
    row = {"configuration_json": json.dumps(config), "configuration_fingerprint": canonical_sha256(config),
           "candidate_id": "synthetic"}
    assert tuning._config_from_proposal(row) == config
    config["warm_start"] = True
    row["configuration_json"] = json.dumps(config)
    row["configuration_fingerprint"] = canonical_sha256(config)
    with pytest.raises(ValueError, match="fixed parameters changed"):
        tuning._config_from_proposal(row)


def test_default_cli_does_not_read_or_fit(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("default CLI must not preflight, load data, fit, or predict")
    monkeypatch.setattr(tuning, "run_tuning", forbidden)
    tuning.main([])
    assert "no model fitted" in capsys.readouterr().out


def test_comparison_frame_requires_unique_complete_fold_keys(tmp_path) -> None:
    path = tmp_path / "reference.csv"
    pd.DataFrame({"fold_id": ["fold_1", "fold_1"], "timestamp": ["2011-01-01", "2011-01-01"],
                  "actual": [1, 1], "prediction": [1, 1]}).to_csv(path, index=False)
    with pytest.raises(RuntimeError, match="invalid OOF inventory"):
        tuning._load_reference_frame(path, None, "prediction")


def test_reference_reuse_preflight_is_metadata_only() -> None:
    info = tuning._preflight(load_data=False)
    assert len(info["reference_reuse"]) == 5
    assert [item["candidate_id"] for item in info["proposal"]] == [f"gb_cv_{i:03d}" for i in range(1, 31)]
    assert all(item["checkpoint"]["candidate_id"] == "gb_reference" for item in info["reference_reuse"].values())
