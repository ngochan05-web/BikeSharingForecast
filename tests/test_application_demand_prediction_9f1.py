from __future__ import annotations

from datetime import date
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from bikeflow_app.contracts.contract_loader import OUTPUT_CONTRACT_PATH, load_canonical_contract, strict_json_load
from bikeflow_app.exceptions import AuthorizationDenied, InputValidationError
from bikeflow_app.services.authorization import AuthorizationGuard
from bikeflow_app.services.export_service import CsvExportService
from bikeflow_app.services.friendly_prediction_adapter import (
    SEASON_CODES,
    TEMPERATURE_LEVEL_VALUES,
    WEATHER_CODES,
    WIND_LEVEL_VALUES,
    season_code,
    weather_inputs,
    workingday_code,
)
from bikeflow_app.services.prediction_request_service import PredictionRequestService
from bikeflow_app.services.prediction_service import PredictionOutputService, PredictionService


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = load_canonical_contract(ROOT)
WEATHER = {"weathersit": 1, "temp": 0.5, "atemp": 0.48, "hum": 0.55, "windspeed": 0.2}


class _FakeAuthorizer:
    def __init__(self, allowed: bool):
        self.allowed = allowed

    def require(self, capability: str) -> None:
        if capability != "demo_prediction" or not self.allowed:
            raise AuthorizationDenied("synthetic authorization denied")


class _FakePredictor:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)
        self.calls = 0
        self.last_shape = None

    def predict_raw(self, ordered_raw_inputs: pd.DataFrame):
        self.calls += 1
        self.last_shape = ordered_raw_inputs.shape
        return self.values


def _single_request():
    return PredictionRequestService(CONTRACT).prepare_single_hour(
        selected_date=date(2026, 6, 15), hour=8, season=2, holiday=0, workingday=1,
        weather=WEATHER, scenario_label="synthetic scenario",
        assumption_label="synthetic normalized weather assumptions",
    )


def _daily_request():
    return PredictionRequestService(CONTRACT).prepare_fixed_origin_24_hour(
        selected_date=date(2026, 6, 15), season=2, holiday=0, workingday=1,
        hourly_weather=[dict(WEATHER) for _ in range(24)],
        scenario_label="synthetic 24-hour scenario",
        assumption_label="24 separately supplied synthetic test rows",
    )


def _prediction_service(predictor, allowed=True):
    output = PredictionOutputService(
        strict_json_load(ROOT / OUTPUT_CONTRACT_PATH)["columns"],
        CONTRACT["model"]["configuration_fingerprint"],
    )
    return PredictionService(CONTRACT, _FakeAuthorizer(allowed), predictor, output)


def test_single_hour_calendar_adapter_keeps_metadata_out_of_raw_features():
    request = _single_request()
    assert request.raw_inputs.shape == (1, 11)
    assert list(request.raw_inputs.columns) == CONTRACT["input_schema"]["required_order"]
    assert request.raw_inputs.loc[0, "weekday"] == 1  # Monday, Sunday=0
    assert request.raw_inputs.loc[0, "season"] == 2  # explicitly supplied
    assert "timestamp" not in request.raw_inputs.columns
    assert request.metadata[0]["timestamp"] == "2026-06-15T08:00:00"
    assert request.validation_status == "VALIDATED_PREVIEW_ONLY"


def test_fixed_origin_adapter_requires_all_24_weather_rows_and_orders_hours():
    request = _daily_request()
    assert request.raw_inputs.shape == (24, 11)
    assert [item["forecast_hour_index"] for item in request.metadata] == list(range(24))
    assert request.metadata[0]["timestamp"] == "2026-06-15T00:00:00"
    assert request.metadata[-1]["timestamp"] == "2026-06-15T23:00:00"
    assert all(item["forecast_origin"] == request.metadata[0]["forecast_origin"] for item in request.metadata)
    with pytest.raises(InputValidationError, match="24 bộ weather"):
        PredictionRequestService(CONTRACT).prepare_fixed_origin_24_hour(
            selected_date=date(2026, 6, 15), season=2, holiday=0, workingday=1,
            hourly_weather=[dict(WEATHER)] * 23, scenario_label="synthetic",
            assumption_label="synthetic assumption",
        )


def test_request_adapter_rejects_invalid_domain_missing_weather_and_empty_labels():
    with pytest.raises(InputValidationError, match="domain"):
        PredictionRequestService(CONTRACT).prepare_single_hour(
            selected_date=date(2026, 6, 15), hour=8, season=9, holiday=0, workingday=1,
            weather=WEATHER, scenario_label="synthetic", assumption_label="synthetic",
        )
    missing = dict(WEATHER)
    missing.pop("hum")
    with pytest.raises(InputValidationError, match="thiếu"):
        PredictionRequestService(CONTRACT).prepare_single_hour(
            selected_date=date(2026, 6, 15), hour=8, season=2, holiday=0, workingday=1,
            weather=missing, scenario_label="synthetic", assumption_label="synthetic",
        )
    with pytest.raises(InputValidationError, match="nhãn"):
        PredictionRequestService(CONTRACT).prepare_single_hour(
            selected_date=date(2026, 6, 15), hour=8, season=2, holiday=0, workingday=1,
            weather=WEATHER, scenario_label="", assumption_label="synthetic",
        )


@pytest.mark.parametrize("mode,request_factory,n,expected_shape", [
    ("single_hour", _single_request, 1, (1, 11)),
    ("fixed_origin_24_hour", _daily_request, 24, (24, 11)),
])
def test_synthetic_prediction_service_uses_fake_predictor_and_output_contract(mode, request_factory, n, expected_shape):
    request = request_factory()
    fake = _FakePredictor([-1.125] + [2.375] * (n - 1))
    result = _prediction_service(fake).predict(request.raw_inputs.to_dict("records"), request.metadata, mode=mode)
    assert fake.calls == 1
    assert fake.last_shape == expected_shape
    assert len(result) == n
    assert result.loc[0, "raw_prediction"] == -1.125
    assert result.loc[0, "clipped_prediction"] == 0.0
    assert result.iloc[-1]["raw_prediction"] == (-1.125 if n == 1 else 2.375)
    assert result["timestamp"].tolist() == [meta["timestamp"] for meta in request.metadata]


def test_denied_prediction_does_not_call_synthetic_predictor():
    request = _single_request()
    fake = _FakePredictor([1.0])
    with pytest.raises(AuthorizationDenied):
        _prediction_service(fake, allowed=False).predict(
            request.raw_inputs.to_dict("records"), request.metadata, mode="single_hour"
        )
    assert fake.calls == 0


def test_real_authorization_guard_fails_closed_without_9f1_grant(tmp_path):
    request = _single_request()
    fake = _FakePredictor([1.0])
    guard = AuthorizationGuard(tmp_path, step_scope="9B.3")
    service = PredictionService(
        CONTRACT,
        guard,
        fake,
        PredictionOutputService(
            strict_json_load(ROOT / OUTPUT_CONTRACT_PATH)["columns"],
            CONTRACT["model"]["configuration_fingerprint"],
        ),
    )
    assert guard.is_authorized("demo_prediction") is False
    with pytest.raises(AuthorizationDenied):
        service.predict(request.raw_inputs.to_dict("records"), request.metadata, mode="single_hour")
    assert fake.calls == 0


def test_synthetic_csv_export_preserves_full_precision_and_utf8():
    request = _single_request()
    output = PredictionOutputService(
        strict_json_load(ROOT / OUTPUT_CONTRACT_PATH)["columns"],
        CONTRACT["model"]["configuration_fingerprint"],
    )
    metadata = [request.metadata[0] | {"weather_source_or_scenario": "=SUM(A1:A2)"}]
    result = output.build(
        np.array([12.345678901234567]), metadata
    )
    csv_bytes = CsvExportService(ROOT).to_csv_bytes(result)
    restored = pd.read_csv(BytesIO(csv_bytes))
    assert restored.loc[0, "raw_prediction"] == pytest.approx(12.345678901234567, rel=0, abs=1e-15)
    assert restored.loc[0, "timestamp"] == request.metadata[0]["timestamp"]
    assert b"random_forest_reference" in csv_bytes
    assert restored.loc[0, "weather_source_or_scenario"] == "'=SUM(A1:A2)"


def test_prediction_page_renders_simplified_modes_and_predictions_are_user_triggered():
    app = AppTest.from_file(ROOT / "app.py", default_timeout=30).run()
    app.button[4].click().run()
    assert not app.exception
    assert any("nhu" in str(item.value).lower() for item in app.title)
    assert {button.key: button.disabled for button in app.button}["run_demo_prediction"] is False
    app.radio[0].set_value(app.radio[0].options[1]).run()
    assert not app.exception
    assert any(button.key == "run_demo_prediction" and not button.disabled for button in app.button)


def test_local_demo_authorization_is_bound_to_locked_model_and_denies_research(tmp_path):
    import json
    from bikeflow_app.services.local_demo_authorization import LOCAL_DEMO_POLICY_PATH, LocalDemoAuthorization
    from bikeflow_app.contracts.contract_loader import CANONICAL_CONTRACT_PATH

    contract = {"model": {"method_id": "random_forest_reference", "artifact_sha256": "a" * 64,
                          "configuration_fingerprint": "b" * 64, "preprocessing_fingerprint": "c" * 64}}
    (tmp_path / CANONICAL_CONTRACT_PATH).parent.mkdir(parents=True)
    (tmp_path / CANONICAL_CONTRACT_PATH).write_text(json.dumps(contract), encoding="utf-8")
    policy = {"policy_id": "bikeflow_local_demo_v1", "enabled": True, "scope": "local_demo_only",
              "model_id": "random_forest_reference", "artifact_sha256": "a" * 64,
              "configuration_fingerprint": "b" * 64, "preprocessing_fingerprint": "c" * 64,
              "research_fit_authorized": False, "research_predict_authorized": False,
              "refit_authorized": False, "dataset_access_authorized": False,
              "external_api_authorized": False, "arbitrary_model_uploads_allowed": False}
    path = tmp_path / LOCAL_DEMO_POLICY_PATH
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(policy), encoding="utf-8")
    guard = LocalDemoAuthorization(tmp_path)
    assert guard.is_authorized("model_loading")
    assert guard.is_authorized("demo_prediction")
    assert not guard.is_authorized("research_fit")
    policy["artifact_sha256"] = "d" * 64
    path.write_text(json.dumps(policy), encoding="utf-8")
    assert not guard.is_authorized("demo_prediction")


def test_local_demo_model_load_attempt_is_limited_to_one_per_service(tmp_path):
    from bikeflow_app.services.local_demo_authorization import LocalDemoAuthorization
    from bikeflow_app.exceptions import AuthorizationDenied
    from unittest.mock import patch
    guard = LocalDemoAuthorization(tmp_path)
    with patch.object(guard, "require"):
        guard.consume_model_loading_attempt()
        with pytest.raises(AuthorizationDenied):
            guard.consume_model_loading_attempt()


def test_friendly_adapter_uses_dataset_readme_season_and_weather_codes():
    assert list(SEASON_CODES.values()) == [1, 2, 3, 4]
    assert season_code(list(SEASON_CODES)[1]) == 2
    assert tuple(SEASON_CODES) == ("Mùa xuân", "Mùa hạ", "Mùa thu", "Mùa đông")
    assert list(WEATHER_CODES.values()) == [1, 2, 3, 4]
    assert tuple(WEATHER_CODES) == (
        "Trời quang, ít mây", "Nhiều mây, sương mù",
        "Mưa nhẹ hoặc tuyết nhẹ", "Thời tiết khắc nghiệt",
    )
    mapped = weather_inputs(
        condition=list(WEATHER_CODES)[2], temperature=list(TEMPERATURE_LEVEL_VALUES)[0],
        feels_like=list(TEMPERATURE_LEVEL_VALUES)[-1], humidity=65,
        wind=list(WIND_LEVEL_VALUES)[-1],
    )
    assert mapped == {
        "weathersit": 3, "temp": TEMPERATURE_LEVEL_VALUES[list(TEMPERATURE_LEVEL_VALUES)[0]],
        "atemp": TEMPERATURE_LEVEL_VALUES[list(TEMPERATURE_LEVEL_VALUES)[-1]], "hum": 0.65,
        "windspeed": WIND_LEVEL_VALUES[list(WIND_LEVEL_VALUES)[-1]],
    }


@pytest.mark.parametrize("day,holiday,expected", [
    (date(2026, 6, 21), False, 0),  # Sunday under the Sunday=0 convention.
    (date(2026, 6, 20), False, 0),  # Saturday.
    (date(2026, 6, 15), False, 1),  # Monday.
    (date(2026, 6, 15), True, 0),
])
def test_friendly_calendar_adapter_derives_workday_from_weekday_and_holiday(day, holiday, expected):
    assert workingday_code(day, holiday) == expected


@pytest.mark.parametrize("humidity", [-1, 101, float("nan")])
def test_friendly_weather_adapter_rejects_invalid_humidity(humidity):
    with pytest.raises(InputValidationError):
        weather_inputs(
            condition="Trời quang, ít mây", temperature="Ôn hòa", feels_like="Ôn hòa",
            humidity=humidity, wind="Vừa",
        )
