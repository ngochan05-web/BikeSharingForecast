import hashlib
import json
from pathlib import Path

import pandas as pd

from src import application_protocol as protocol


def _raw_frame():
    return pd.DataFrame([{
        "season": 1, "mnth": 1, "hr": 8, "holiday": 0, "weekday": 1,
        "workingday": 1, "weathersit": 1, "temp": 0.25, "atemp": 0.27,
        "hum": 0.60, "windspeed": 0.10,
    }], columns=protocol.RAW_FEATURES)


def _output_frame():
    return pd.DataFrame([{
        "timestamp": "2012-01-02T08:00:00", "forecast_origin": "2012-01-02T00:00:00",
        "forecast_hour_index": 8, "method_id": "random_forest_reference",
        "configuration_fingerprint": "synthetic-config", "raw_prediction": -2.5,
        "clipped_prediction": 0.0,
    }], columns=("timestamp", "forecast_origin", "forecast_hour_index", "method_id",
                 "configuration_fingerprint", "raw_prediction", "clipped_prediction"))


def test_step9_handoff_valid_and_authorization_stays_closed():
    handoff = {
        "step8_technical_acceptance": True, "error_analysis_technical_acceptance": True,
        "final_model_selected": True, "final_model_configuration_locked": True,
        "final_model_refitted": True, "final_test_evaluation_complete": True,
        "canonical_final_test_metrics_preserved": True, "ready_for_demo_application_preparation": True,
        "demo_application_complete": False, "demo_model_loading_authorized": False,
        "demo_prediction_authorized": False, "research_fit_authorized": False,
        "research_predict_authorized": False, "research_dataset_access_authorized": False,
        "metadata_only_access_authorized": False, "model_selection_reopened": False,
        "test_evaluation_reopened": False, "future_forecast_validated": False,
        "geographic_transfer_validated": False, "academic_acceptance": False,
        "operational_readiness": False, "locked_model": {"method_id": "random_forest_reference"},
    }
    assert protocol.validate_step9_handoff(handoff) == []
    handoff["demo_model_loading_authorized"] = True
    assert any("must remain false" in err for err in protocol.validate_step9_handoff(handoff))


def test_raw_schema_accepts_valid_synthetic_row_and_preserves_input():
    frame = _raw_frame()
    before = frame.copy(deep=True)
    assert protocol.validate_raw_input_frame(frame) == []
    pd.testing.assert_frame_equal(frame, before)


def test_raw_schema_rejects_forbidden_target_and_peak_features():
    frame = _raw_frame().assign(cnt=10)
    assert any("forbidden" in err for err in protocol.validate_raw_input_frame(frame))
    frame = _raw_frame().assign(is_rush_hour=1)
    assert any("forbidden" in err for err in protocol.validate_raw_input_frame(frame))


def test_raw_schema_rejects_wrong_order_missing_and_invalid_codes():
    frame = _raw_frame().loc[:, list(reversed(protocol.RAW_FEATURES))]
    assert protocol.validate_raw_input_frame(frame)
    frame = _raw_frame()
    frame.loc[0, "hr"] = 24
    assert any("hr" in err for err in protocol.validate_raw_input_frame(frame))


def test_raw_schema_rejects_nonfinite_or_missing_values():
    frame = _raw_frame()
    frame.loc[0, "temp"] = float("inf")
    assert any("non-finite" in err for err in protocol.validate_raw_input_frame(frame))
    frame = _raw_frame()
    frame.loc[0, "hum"] = float("nan")
    assert any("missing" in err for err in protocol.validate_raw_input_frame(frame))


def test_prediction_output_contract_checks_clipping_and_hour_index():
    assert protocol.validate_prediction_output(_output_frame()) == []
    invalid = _output_frame()
    invalid.loc[0, "clipped_prediction"] = -2.5
    assert any("clipped_prediction" in err for err in protocol.validate_prediction_output(invalid))
    invalid = _output_frame()
    invalid.loc[0, "forecast_hour_index"] = 24
    assert any("forecast_hour_index" in err for err in protocol.validate_prediction_output(invalid))


def test_pinned_model_path_and_checksum_verification_use_bytes_only(tmp_path):
    artifact = tmp_path / "outputs" / "model.joblib"
    artifact.parent.mkdir()
    artifact.write_bytes(b"synthetic model bytes; never deserialized")
    expected = hashlib.sha256(artifact.read_bytes()).hexdigest()
    result = protocol.verify_model_artifact(tmp_path, "outputs/model.joblib", "outputs/model.joblib", expected)
    assert result["checksum_matches"] is True
    assert result["deserialized"] is False
    assert not protocol.verify_model_artifact(tmp_path, "outputs/model.joblib", "outputs/model.joblib", "0" * 64)["checksum_matches"]
    try:
        protocol.resolve_pinned_artifact(tmp_path, "../model.joblib", "../model.joblib")
    except ValueError:
        pass
    else:
        raise AssertionError("path traversal must be rejected")


def test_strict_json_round_trip_rejects_nan():
    serialized = protocol.strict_json_bytes({"academic_acceptance": False, "metric": 1.25})
    assert json.loads(serialized.decode("utf-8"))["academic_acceptance"] is False
    try:
        protocol.strict_json_bytes({"bad": float("nan")})
    except ValueError:
        pass
    else:
        raise AssertionError("strict JSON must reject NaN")


def test_module_has_no_model_loading_or_prediction_path():
    source = Path(protocol.__file__).read_text(encoding="utf-8")
    assert "joblib.load" not in source
    assert "pickle.load" not in source
    assert "estimator.predict(" not in source
    assert not hasattr(protocol, "load_model")
    assert not hasattr(protocol, "predict")
