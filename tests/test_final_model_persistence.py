import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

from src.final_model_persistence import load_verified_synthetic_model, persist_synthetic_model, read_prediction_checkpoint, write_prediction_checkpoint
from src.final_evaluation_synthetic import make_synthetic_provider


def test_synthetic_model_atomic_round_trip_and_checksum(tmp_path):
    X, y, _ = make_synthetic_provider().development()
    model = DummyRegressor().fit(X[["hr"]], y)
    record = persist_synthetic_model(model, "demo", {"scope": "synthetic", "complete": True, "configuration_fingerprint": "cfg", "fit_scope": "synthetic fixture"}, tmp_path)
    loaded, metadata = load_verified_synthetic_model("demo", tmp_path, expected_configuration_fingerprint="cfg")
    assert metadata["model_sha256"] == record["model_sha256"]
    assert np.array_equal(model.predict(X[["hr"]]), loaded.predict(X[["hr"]]))
    with pytest.raises(FileExistsError):
        persist_synthetic_model(model, "demo", {"scope": "synthetic", "complete": True}, tmp_path)


def test_model_load_rejects_wrong_scope_and_configuration(tmp_path):
    model = DummyRegressor().fit([[0], [1]], [2, 3])
    with pytest.raises(PermissionError):
        persist_synthetic_model(model, "bad", {"scope": "research", "complete": True}, tmp_path)
    persist_synthetic_model(model, "ok", {"scope": "synthetic", "complete": True, "configuration_fingerprint": "a"}, tmp_path)
    with pytest.raises(ValueError):
        load_verified_synthetic_model("ok", tmp_path, expected_configuration_fingerprint="b")


def test_prediction_checkpoint_preserves_identity_and_detects_corruption(tmp_path):
    import pandas as pd
    rows = pd.DataFrame({"method_id": ["m", "m"], "row_identifier": [2, 7], "timestamp": ["2024-01-01T00:00", "2024-01-01T01:00"], "forecast_origin": ["2024-01-01T00:00"] * 2, "forecast_hour_index": [0, 1], "raw_prediction": [-1.0, 2.0], "clipped_prediction": [0.0, 2.0], "clipping_applied": [True, False]})
    record = write_prediction_checkpoint(rows, tmp_path / "rows.csv", provenance={"scope": "synthetic", "complete": True, "method_id": "m"})
    actual, metadata = read_prediction_checkpoint(tmp_path / "rows.csv", expected_sha256=record["sha256"], expected_rows=2)
    assert actual.row_identifier.tolist() == [2, 7]
    assert metadata["scope"] == "synthetic"
    (tmp_path / "rows.csv").write_text("corrupt", encoding="utf-8")
    with pytest.raises(ValueError):
        read_prediction_checkpoint(tmp_path / "rows.csv", expected_sha256=record["sha256"], expected_rows=2)

