from __future__ import annotations

import json
import io
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bikeflow_app.contracts.contract_loader import (
    AUTHORIZATION_CONTRACT_PATH,
    CANONICAL_CONTRACT_PATH,
    OUTPUT_CONTRACT_PATH,
    RECONCILED_HANDOFF_PATH,
    load_canonical_contract,
)
from bikeflow_app.exceptions import AuthorizationDenied
from bikeflow_app.services.authorization import AuthorizationGuard
from bikeflow_app.services.export_service import CsvExportService
from bikeflow_app.services.prediction_service import PredictionOutputService


ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def _copy_contracts(tmp_path: Path) -> dict:
    for relative in (CANONICAL_CONTRACT_PATH, AUTHORIZATION_CONTRACT_PATH, RECONCILED_HANDOFF_PATH):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    canonical = json.loads((tmp_path / CANONICAL_CONTRACT_PATH).read_text(encoding="utf-8"))
    return canonical


def _auth_record(canonical: dict, grants: dict[str, bool], record_id: str) -> dict:
    model = canonical["model"]
    return {
        "record_type": "model_service_authorization",
        "record_id": record_id,
        "confirmation_source": "explicit_user_or_group_confirmation",
        "confirmation_reference": "synthetic test fixture",
        "step_scope": "9B.3",
        "scope": "one_reload_and_two_demo_predictions",
        "model_id": model["method_id"],
        "artifact_sha256": model["artifact_sha256"],
        "configuration_fingerprint": model["configuration_fingerprint"],
        "grants": grants,
        "max_deserialization_attempts": 1,
        "max_demo_predict_calls": 2,
        "max_demo_prediction_rows": 25,
        "research_fit_authorized": False,
        "research_predict_authorized": False,
        "refit_authorized": False,
        "dataset_access_authorized": False,
        "other_model_loading_authorized": False,
    }


def test_step9b3_authorization_limits_one_load_and_two_predict_attempts(tmp_path):
    canonical = _copy_contracts(tmp_path)
    handoff = json.loads((tmp_path / RECONCILED_HANDOFF_PATH).read_text(encoding="utf-8"))
    handoff.update(academic_acceptance=False, operational_readiness=False)
    _write_json(tmp_path / RECONCILED_HANDOFF_PATH, handoff)
    base = json.loads((tmp_path / AUTHORIZATION_CONTRACT_PATH).read_text(encoding="utf-8"))
    base.update(research_fit_authorized=False, research_predict_authorized=False,
                research_dataset_access_authorized=False)
    _write_json(tmp_path / AUTHORIZATION_CONTRACT_PATH, base)
    auth_root = tmp_path / "outputs/application/model_service/demo"
    _write_json(auth_root / "model_reload_authorization_confirmation.json",
                _auth_record(canonical, {"model_loading": True, "demo_prediction": False}, "test-load"))
    _write_json(auth_root / "demo_prediction_authorization_confirmation.json",
                _auth_record(canonical, {"model_loading": False, "demo_prediction": True}, "test-predict"))

    load_guard = AuthorizationGuard(tmp_path, step_scope="9B.3")
    assert load_guard.is_authorized("model_loading")
    load_guard.consume_model_loading_attempt(
        model_sha256=canonical["model"]["artifact_sha256"],
        configuration_fingerprint=canonical["model"]["configuration_fingerprint"],
    )
    assert not load_guard.is_authorized("model_loading")
    with pytest.raises(AuthorizationDenied):
        load_guard.consume_model_loading_attempt(
            model_sha256=canonical["model"]["artifact_sha256"],
            configuration_fingerprint=canonical["model"]["configuration_fingerprint"],
        )

    predict_guard = AuthorizationGuard(tmp_path, step_scope="9B.3")
    assert predict_guard.is_authorized("demo_prediction")
    predict_guard.consume_demo_prediction_attempt(row_count=1, scenario_id="single_hour")
    predict_guard.consume_demo_prediction_attempt(row_count=24, scenario_id="fixed_origin_24_hour")
    assert not predict_guard.is_authorized("demo_prediction")
    with pytest.raises(AuthorizationDenied):
        predict_guard.consume_demo_prediction_attempt(row_count=1, scenario_id="extra")


def test_prediction_output_preserves_identity_and_clips_without_rounding():
    canonical = load_canonical_contract(ROOT)
    output_contract = json.loads((ROOT / OUTPUT_CONTRACT_PATH).read_text(encoding="utf-8"))
    output = PredictionOutputService(
        output_contract["columns"], canonical["model"]["configuration_fingerprint"]
    ).build(
        np.array([-2.125, 4.375]),
        [
            {"timestamp": f"2026-06-15T0{i}:00:00", "forecast_origin": "2026-06-15T00:00:00",
             "forecast_hour_index": i, "weather_source_or_scenario": "synthetic-test",
             "assumption_label": "synthetic only", "row_identity": f"row-{i}"}
            for i in (1, 2)
        ],
    )
    assert output["row_identity"].tolist() == ["row-1", "row-2"]
    assert output["raw_prediction"].tolist() == [-2.125, 4.375]
    assert output["clipped_prediction"].tolist() == [0.0, 4.375]


def test_csv_export_accepts_identity_extension_and_keeps_full_precision():
    canonical = load_canonical_contract(ROOT)
    output_contract = json.loads((ROOT / OUTPUT_CONTRACT_PATH).read_text(encoding="utf-8"))
    frame = pd.DataFrame([{
        "timestamp": "2026-06-15T08:00:00", "forecast_origin": "2026-06-15T00:00:00",
        "forecast_hour_index": 8, "method_id": "random_forest_reference",
        "configuration_fingerprint": canonical["model"]["configuration_fingerprint"],
        "raw_prediction": 23.12345678901234, "clipped_prediction": 23.12345678901234,
        "weather_source_or_scenario": "synthetic_test", "assumption_label": "hypothetical",
        "row_identity": "synthetic-8",
    }], columns=[*output_contract["columns"], "row_identity"])
    payload = CsvExportService(ROOT).to_csv_bytes(frame)
    round_trip = pd.read_csv(io.BytesIO(payload))
    assert round_trip["row_identity"].tolist() == ["synthetic-8"]
    assert round_trip["clipped_prediction"].iloc[0] == frame["clipped_prediction"].iloc[0]
