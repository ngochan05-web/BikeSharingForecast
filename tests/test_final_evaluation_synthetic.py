import json
import sys

from src.final_evaluation_synthetic import main, run_synthetic, verify_synthetic_artifacts
from src.final_refit_pipeline import METHOD_IDS


def test_synthetic_end_to_end_scope_accounting_and_target_order(tmp_path):
    report = run_synthetic(output_root=tmp_path / "pipeline")
    assert report["scope"] == "synthetic_only"
    assert report["physical_fit_calls"] == 4
    assert report["physical_test_prediction_calls"] == 4
    assert report["diagnostic_prediction_calls"] == 4
    assert report["prediction_identities"] == 4 * 72
    assert report["metric_rows"] == 8
    assert report["synthetic_test_target_loaded_after_all_prediction_checkpoints"] is True
    assert report["research_fit_calls"] == report["research_predict_calls"] == 0
    assert report["final_model_selected"] is False
    assert len(list((tmp_path / "pipeline" / "synthetic_models").glob("*.joblib"))) == 4
    loaded = json.loads((tmp_path / "pipeline" / "final_pipeline_preparation_report.json").read_text(encoding="utf-8"))
    assert loaded["scope"] == report["scope"]
    resumed = verify_synthetic_artifacts(tmp_path / "pipeline")
    assert resumed["verified"] is True
    assert resumed["new_fit_calls"] == resumed["new_predict_calls"] == 0
    assert len(resumed["prediction_checkpoints"]) == len(METHOD_IDS)


def test_default_entrypoint_is_status_only(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["final_evaluation_synthetic"])
    assert main() == 0
    assert "remain unauthorized" in capsys.readouterr().out

