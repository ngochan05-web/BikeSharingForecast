import json

import numpy as np
import pandas as pd
import pytest

from src import random_forest_cv_experiment as experiment


def test_summary_uses_population_sd_and_pooled_oof_values():
    metrics = pd.DataFrame({"prediction_type":["clipped"]*2,"mae":[1.0,3.0],
                            "rmse":[2.0,4.0],"r2":[0.5,0.25]})
    oof = pd.DataFrame({"actual":[1.0,3.0,5.0],"clipped_prediction":[1.0,1.0,4.0]})
    result = experiment._summarize(metrics, oof, "clipped")
    assert result["mean_fold_mae"] == 2.0
    assert result["std_fold_mae"] == 1.0
    assert result["pooled_oof_mae"] == pytest.approx(1.0)
    assert result["total_oof_samples"] == 3


def test_preflight_verifies_reference_configuration_and_scope():
    result = experiment.preflight()
    assert result["status"] == "PASS"
    assert result["outer_train_rows"] == 10437
    assert result["feature_count"] == 18
    assert result["outer_validation_or_test_loaded"] is False
    assert result["tuning_authorized"] is False


def test_strict_json_reader_rejects_nonstandard_constants(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(ValueError):
        experiment._load_json(path)


def test_default_entrypoint_does_not_run_research(monkeypatch, capsys):
    import sys
    monkeypatch.setattr(sys, "argv", ["random_forest_cv_experiment"])
    def forbidden():
        raise AssertionError("research execution must require the explicit flag")
    monkeypatch.setattr(experiment, "run_reference_cv", forbidden)
    assert experiment.main() == 0
    assert "not run by default" in capsys.readouterr().out


def test_reference_configuration_has_fixed_resource_policy():
    assert experiment.REFERENCE_PARAMS["n_estimators"] == 100
    assert experiment.REFERENCE_PARAMS["random_state"] == 42
    assert experiment.REFERENCE_PARAMS["n_jobs"] == 2
    assert experiment.REFERENCE_PARAMS["max_depth"] is None
