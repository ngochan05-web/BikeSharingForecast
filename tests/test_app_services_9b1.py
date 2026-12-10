from __future__ import annotations

import json
import csv
import hashlib
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bikeflow_app.contracts.contract_loader import load_canonical_contract
from bikeflow_app.exceptions import (
    ArtifactError, AuthorizationDenied, InputValidationError, PredictionOutputError,
)
from bikeflow_app.services.artifact_service import ArtifactService
from bikeflow_app.services.authorization import AuthorizationGuard
from bikeflow_app.services.export_service import CsvExportService
from bikeflow_app.services.input_validator import InputValidator
from bikeflow_app.services.model_service import ModelService
from bikeflow_app.services import model_service as model_service_module
from bikeflow_app.services.prediction_service import (
    PredictionOutputService, PredictionService,
)

ROOT = Path(__file__).resolve().parents[1]


def valid_row(contract):
    values = {"season": 1, "mnth": 1, "hr": 0, "holiday": 0, "weekday": 0,
              "workingday": 0, "weathersit": 1, "temp": .2, "atemp": .2,
              "hum": .5, "windspeed": .1}
    return {key: values[key] for key in contract["input_schema"]["required_order"]}


class Deny:
    def __init__(self):
        self.calls = []
    def require(self, capability):
        self.calls.append(capability)
        raise AuthorizationDenied("denied")


class Allow:
    def require(self, capability):
        assert capability == "demo_prediction"


class FakePredictor:
    def __init__(self, result):
        self.result, self.calls = result, 0
    def predict_raw(self, frame):
        self.calls += 1
        return self.result


def test_validator_orders_contract_and_does_not_mutate():
    contract = load_canonical_contract(ROOT)
    validator = InputValidator(contract)
    row = valid_row(contract)
    original = dict(row)
    result = validator.build_ordered_input_dataframe([row])
    assert list(result.columns) == contract["input_schema"]["required_order"]
    assert row == original


@pytest.mark.parametrize("mutation", [
    lambda x: x.pop("hr"), lambda x: x.update(extra=1), lambda x: x.update(cnt=2),
    lambda x: x.update(hr=1.5), lambda x: x.update(holiday=2),
    lambda x: x.update(temp=float("nan")), lambda x: x.update(hum=float("inf")),
])
def test_validator_rejects_invalid_fields(mutation):
    contract = load_canonical_contract(ROOT)
    row = valid_row(contract)
    mutation(row)
    with pytest.raises(InputValidationError):
        InputValidator(contract).validate_single_input(row, allow_reorder=True)


def test_validator_requires_nonempty_batch_and_strict_order():
    contract = load_canonical_contract(ROOT)
    validator = InputValidator(contract)
    with pytest.raises(InputValidationError):
        validator.validate_batch_input([])
    row = valid_row(contract)
    shuffled = dict(reversed(list(row.items())))
    with pytest.raises(InputValidationError):
        validator.validate_single_input(shuffled)
    assert validator.validate_single_input(shuffled, allow_reorder=True)["hr"] == 0


def test_calendar_adapter_uses_explicit_weekday_convention():
    contract = load_canonical_contract(ROOT)
    row = valid_row(contract)
    InputValidator.validate_calendar_consistency("2012-01-01T00:00:00", row, weekday_code_convention="sunday_zero")
    with pytest.raises(InputValidationError):
        InputValidator.validate_calendar_consistency("2012-01-02T00:00:00", row, weekday_code_convention="sunday_zero")


def test_artifact_service_rejects_traversal_and_dataset_paths(tmp_path):
    service = ArtifactService(tmp_path)
    with pytest.raises(ArtifactError):
        service._safe_path("../outside.json")
    with pytest.raises(ArtifactError):
        service._safe_path("data/processed/file.csv")


def _artifact_workspace(tmp_path, artifact_id, rel_path, payload):
    root = tmp_path
    artifact = root / rel_path
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes(payload)
    registry = root / "outputs/application/preparation/application_artifact_registry.csv"
    registry.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(payload).hexdigest()
    with registry.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["artifact_id", "relative_path", "purpose", "exists", "size_bytes", "sha256", "access_mode"])
        writer.writeheader()
        writer.writerow({"artifact_id": artifact_id, "relative_path": rel_path, "purpose": "synthetic test", "exists": "True", "size_bytes": len(payload), "sha256": digest, "access_mode": "synthetic"})
    snapshot = root / "outputs/verification/application_9a1_protected_sha256_after.json"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    snapshot.write_text(json.dumps({"files": [{"path": "outputs/application/preparation/application_artifact_registry.csv", "sha256": hashlib.sha256(registry.read_bytes()).hexdigest()}]}), encoding="utf-8")
    return ArtifactService(root), artifact


def test_artifact_service_reads_registered_synthetic_json(tmp_path):
    service, _ = _artifact_workspace(tmp_path, "fixture", "outputs/app/fixture.json", b'{"value": 7}')
    assert service.read_json("fixture") == {"value": 7}


def test_artifact_service_rejects_missing_or_corrupted_artifacts(tmp_path):
    service, artifact = _artifact_workspace(tmp_path, "fixture", "outputs/app/fixture.json", b'{"value": 7}')
    with pytest.raises(ArtifactError):
        service.read_json("absent")
    artifact.write_bytes(b'{"value": 8}')
    with pytest.raises(ArtifactError):
        service.read_json("fixture")


def test_artifact_service_validates_json_and_csv_schema(tmp_path):
    service, _ = _artifact_workspace(tmp_path, "fixture", "outputs/app/fixture.json", b"not json")
    with pytest.raises(ArtifactError):
        service.read_json("fixture")
    csv_service, _ = _artifact_workspace(tmp_path, "table", "outputs/app/table.csv", b"a,b\n1,2\n")
    with pytest.raises(ArtifactError):
        csv_service.read_csv("table", expected_columns=("a", "c"))


def test_model_service_denies_loading_before_verifier_or_loader():
    class Never:
        def verify(self):
            raise AssertionError("verification must not run after denied authorization")
        def load(self, path):
            raise AssertionError("loader must not run")
    service = ModelService(ROOT, authorization=Deny(), verifier=Never(), loader=Never())
    with pytest.raises(AuthorizationDenied):
        service.load_verified_model()


def _synthetic_model_verifier(tmp_path, monkeypatch, *, corrupt_sha=False, corrupt_fingerprint=False, corrupt_environment=False):
    payload = b"synthetic-model-bytes-not-a-real-estimator"
    rel = "outputs/synthetic/fake-model.bin"
    model_path = tmp_path / rel
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    fp = "a" * 64
    canonical = {"model": {"method_id": "random_forest_reference", "artifact_path": rel,
                "artifact_sha256": digest, "configuration_fingerprint": fp,
                "preprocessing_fingerprint": "b" * 64, "feature_schema_fingerprint": "c" * 64}}
    service = {"artifact_path": rel, "artifact_size_bytes": len(payload),
               "artifact_sha256": "0" * 64 if corrupt_sha else digest,
               "configuration_fingerprint": fp, "preprocessing_fingerprint": "b" * 64,
               "feature_schema_fingerprint": "c" * 64}
    sidecar = {"model_sha256": digest, "configuration_fingerprint": fp,
               "preprocessing_fingerprint": "b" * 64, "feature_schema_fingerprint": "c" * 64,
               "method_id": "random_forest_reference", "complete": True,
               "python_version": model_service_module.platform.python_version(),
               "scikit_learn_version": "1", "numpy_version": "1", "pandas_version": "1", "joblib_version": "1"}
    if corrupt_fingerprint:
        sidecar["configuration_fingerprint"] = "d" * 64
    if corrupt_environment:
        sidecar["python_version"] = "0.0"
    values = {"canonical": canonical, "service": service, "sidecar": sidecar}
    def fake_json(path):
        name = Path(path).name
        if name == "canonical_application_input_contract.json": return values["canonical"]
        if name == "application_model_service_contract.json": return values["service"]
        if name.endswith("random_forest_reference.json"): return values["sidecar"]
        raise AssertionError(f"unexpected JSON path: {path}")
    monkeypatch.setattr(model_service_module, "strict_json_load", fake_json)
    monkeypatch.setattr(model_service_module, "MODEL_SERVICE_CONTRACT_PATH", Path("application_model_service_contract.json"))
    monkeypatch.setattr(model_service_module, "CANONICAL_CONTRACT_PATH", Path("canonical_application_input_contract.json"))
    monkeypatch.setattr(model_service_module, "SIDECAR_PATH", Path("random_forest_reference.json"))
    manifest = tmp_path / model_service_module.REFIT_MANIFEST_PATH
    manifest.parent.mkdir(parents=True)
    import csv as csv_module
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv_module.DictWriter(stream, fieldnames=["relative_path", "sha256", "verification_status"])
        writer.writeheader(); writer.writerow({"relative_path": rel, "sha256": digest, "verification_status": "PASS"})
    monkeypatch.setattr(model_service_module, "_version", lambda package: "1")
    return model_service_module.ModelArtifactVerifier(tmp_path)


def test_model_artifact_verifier_checks_synthetic_bytes_without_deserializing(tmp_path, monkeypatch):
    receipt = _synthetic_model_verifier(tmp_path, monkeypatch).verify()
    assert receipt.deserialized is False
    assert receipt.relative_path == "outputs/synthetic/fake-model.bin"


@pytest.mark.parametrize("fault", ["sha", "fingerprint", "environment"])
def test_model_artifact_verifier_fails_closed_on_synthetic_mismatch(tmp_path, monkeypatch, fault):
    verifier = _synthetic_model_verifier(tmp_path, monkeypatch,
        corrupt_sha=fault == "sha", corrupt_fingerprint=fault == "fingerprint",
        corrupt_environment=fault == "environment")
    with pytest.raises(ArtifactError):
        verifier.verify()


def test_authorization_guard_is_closed_without_confirmation_record(tmp_path):
    assert AuthorizationGuard(tmp_path).is_authorized("model_loading") is False
    assert AuthorizationGuard(tmp_path).is_authorized("demo_prediction") is False
    assert AuthorizationGuard(tmp_path).is_authorized("research_fit") is False


def output_service(contract):
    columns = json.loads((ROOT / "outputs/application/preparation/application_output_contract.json").read_text(encoding="utf-8"))["columns"]
    return PredictionOutputService(columns, contract["model"]["configuration_fingerprint"])


def test_prediction_output_clips_negative_and_preserves_raw():
    contract = load_canonical_contract(ROOT)
    metadata = [{"timestamp": "2026-01-01T00:00:00", "forecast_origin": "2026-01-01T00:00:00",
                 "forecast_hour_index": 0, "weather_source_or_scenario": "synthetic",
                 "assumption_label": "synthetic fixture"}]
    frame = output_service(contract).build(np.array([-2.75]), metadata)
    assert frame.loc[0, "raw_prediction"] == -2.75
    assert frame.loc[0, "clipped_prediction"] == 0
    assert "actual" not in frame and "cnt" not in frame


def test_prediction_output_rejects_bad_shape_and_nonfinite():
    contract = load_canonical_contract(ROOT)
    service = output_service(contract)
    meta = [{"timestamp": "x", "forecast_origin": "x", "forecast_hour_index": 0,
             "weather_source_or_scenario": "synthetic", "assumption_label": "synthetic"}]
    with pytest.raises(PredictionOutputError):
        service.build([[1.0]], meta)
    with pytest.raises(PredictionOutputError):
        service.build([float("nan")], meta)


def test_24_hour_request_requires_origin_and_contiguous_hours():
    origin = datetime(2026, 1, 1)
    meta = [{"timestamp": (origin + timedelta(hours=i)).isoformat(),
             "forecast_origin": origin.isoformat(), "forecast_hour_index": i,
             "weather_source_or_scenario": "scenario", "assumption_label": "synthetic"}
            for i in range(24)]
    PredictionService.validate_request_shape("fixed_origin_24_hour", meta)
    meta[8]["forecast_hour_index"] = 9
    with pytest.raises(InputValidationError):
        PredictionService.validate_request_shape("fixed_origin_24_hour", meta)


def test_prediction_service_authorizes_before_predictor_call():
    contract = load_canonical_contract(ROOT)
    predictor = FakePredictor([4.0])
    service = PredictionService(contract, Deny(), predictor, output_service(contract))
    metadata = [{"timestamp": "2026-01-01T00:00:00", "forecast_origin": "2026-01-01T00:00:00",
                 "forecast_hour_index": 0, "weather_source_or_scenario": "synthetic",
                 "assumption_label": "synthetic"}]
    with pytest.raises(AuthorizationDenied):
        service.predict([valid_row(contract)], metadata, mode="single_hour")
    assert predictor.calls == 0


def test_synthetic_single_hour_prediction_flow():
    contract = load_canonical_contract(ROOT)
    row = valid_row(contract)
    row["weekday"] = 4  # 2026-01-01 under the saved Sunday-zero convention
    predictor = FakePredictor(np.array([-1.25]))
    service = PredictionService(contract, Allow(), predictor, output_service(contract))
    metadata = [{"timestamp": "2026-01-01T00:00:00", "forecast_origin": "2026-01-01T00:00:00",
                 "forecast_hour_index": 0, "weather_source_or_scenario": "synthetic scenario",
                 "assumption_label": "synthetic test only"}]
    result = service.predict([row], metadata, mode="single_hour")
    assert predictor.calls == 1
    assert result.loc[0, "raw_prediction"] == -1.25
    assert result.loc[0, "clipped_prediction"] == 0.0


def test_synthetic_fixed_origin_24_hour_prediction_flow():
    contract = load_canonical_contract(ROOT)
    predictor = FakePredictor(np.arange(24, dtype=float))
    service = PredictionService(contract, Allow(), predictor, output_service(contract))
    origin = datetime(2026, 1, 1)
    metadata = [{"timestamp": (origin + timedelta(hours=i)).isoformat(),
                 "forecast_origin": origin.isoformat(), "forecast_hour_index": i,
                 "weather_source_or_scenario": "synthetic scenario",
                 "assumption_label": "synthetic test only"} for i in range(24)]
    row = valid_row(contract)
    row["weekday"] = 4
    rows = [dict(row, hr=i) for i in range(24)]
    result = service.predict(rows, metadata,
                             mode="fixed_origin_24_hour")
    assert predictor.calls == 1
    assert len(result) == 24
    assert result["forecast_hour_index"].tolist() == list(range(24))


def test_csv_export_is_bytes_full_precision_and_formula_safe(tmp_path):
    service = CsvExportService(ROOT)
    columns = service.columns
    row = {"timestamp": "2026-01-01T00:00:00", "forecast_origin": "2026-01-01T00:00:00",
           "forecast_hour_index": 0, "method_id": "random_forest_reference",
           "configuration_fingerprint": "abc", "raw_prediction": 1.123456789012345,
           "clipped_prediction": 1.123456789012345,
           "weather_source_or_scenario": "=1+1", "assumption_label": "synthetic"}
    frame = pd.DataFrame([[row[c] for c in columns]], columns=columns)
    payload = service.to_csv_bytes(frame).decode("utf-8")
    assert "'=1+1" in payload
    assert "1.123456789012345" in payload
    assert "actual" not in payload


def test_csv_export_rejects_target_column():
    service = CsvExportService(ROOT)
    frame = pd.DataFrame(columns=service.columns + ["actual"])
    with pytest.raises(ValueError):
        service.to_csv_bytes(frame)
